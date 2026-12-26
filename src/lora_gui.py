#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
lora_gui.py — простое tkinter-приложение для внедрения (слияния) LoRA в скачанную модель.

Пользователь указывает три вещи:
  1. папку с оригинальной моделью (как её разложила Strata, напр. D:\StrataModels\models\nvidia-fp4-local-rufix
     или …\heretic-rufix);
  2. файл LoRA (GGUF);
  3. папку, куда положить готовую модель.
Файл, в который вливается LoRA, приложение определяет само: в папке модели приоритет у trunk-вью
(trunk*.gguf с меткой .prepared.json), затем сплит-1 (*-00001-of-*.gguf), затем прочие GGUF
(dense*.gguf NVIDIA FP4-Local — output.weight там Q8_0); кандидат проверяется на совместимость
(отдельный output.weight типа Q6_K/Q8_0, архитектура qwen4exp, LoRA нацелена только на него).

Обёртка над скриптами проекта (src\):
  «Проверить»          → merge_ru_fix.py inspect  (валидация, ничего не пишет)
  «Выполнить слияние»  → merge_ru_fix.py merge    (копия модели + патч только output.weight)
                          затем автоматически: патч general.name именем сборки (merge_ru_fix.py name)
  «Проверить результат»→ merge_ru_fix.py verify
  «Упаковать в Strata» → package_ui.py            (автосборка trunk-вью, Custom-сборка + бэкап)

Всё выполняется в дочернем процессе с потоковым чтением вывода: прогресс-бар, журнал, отмена.
Запуск: двойной клик по «Запуск GUI.bat» или python src\lora_gui.py
"""
from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# ---- значения по умолчанию (та же раскладка, что в package_ui.py) ----
# Актуальная раскладка: D:\StrataModels\models\{heretic-rufix, nvidia-fp4-local-rufix}.
# GUI работает с любой из них: файл слияния (trunk-вью / сплит-1 / dense*.gguf) определяется автоматически.
DEF_MODEL_DIR = r"D:\StrataModels\models\nvidia-fp4-local-rufix"
DEF_LORA = str(HERE / "qwen4-35b-a3b-ru-fix.gguf")
DEF_RESULT_DIR = r"D:\StrataModels\models\nvidia-fp4-local-lora"
DEF_LABEL = "Russian-Fix"
DEF_SUFFIX = "rufix"   # суффикс имени результата: <имя модели>-<суффикс>.gguf

# строка прогресса merge_ru_fix.py:  "  merge  45.2%  8.94 GB / 19.92 GB  447.0 MB/s  ETA 3m 48s"
PROG_RE = re.compile(r"\b(copy|merge)\s+(\d+(?:\.\d+)?)%\s+(.*?)ETA\s+(\S+)")
# строка прогресса verify:  "  verify  65.2%  (0m 19s)"
VPROG_RE = re.compile(r"\bverify\s+(\d+(?:\.\d+)?)%\s+\(([^)]*)\)")
# имя сплита: *-00001-of-00002.gguf и т.п.
SPLIT_RE = re.compile(r"-0000\d+-of-\d+\.gguf$", re.IGNORECASE)
# имя части сплита с разбором: <base>-0000N-of-M.gguf
SPLIT_PART_RE = re.compile(r"^(?P<base>.+)-0000(?P<n>\d+)-of-(?P<total>\d+)\.gguf$", re.IGNORECASE)


def _link_or_copy(src: Path, dst: Path) -> str:
    """Hard link src -> dst (тот же том NTFS: без доп. места), иначе копирование. Не перезаписывает чужой файл."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return "exists"
        raise FileExistsError(f"{dst} уже существует другим размером")
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


class LoraGUI:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Внедрение LoRA в модель (GGUF) — LoRA Injector")
        self.root.minsize(900, 640)

        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.proc: subprocess.Popen | None = None
        self.running = False
        self._pack_after = False      # авто-упаковка после успешного слияния
        self._last_merge_target: Path | None = None  # файл слияния последней попытки (для переноса частей сплита)
        self.target: Path | None = None   # определённый файл для слияния
        self._target_sig = None           # сигнатура папки/LoRA, для которой сделан поиск

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll)
        self.root.after(300, self.detect_target)   # попробовать определить сразу

    # -------------------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        pad = dict(padx=8, pady=4)

        frm = ttk.LabelFrame(self.root, text="Файлы")
        frm.pack(fill="x", **pad)
        frm.columnconfigure(1, weight=1)

        self.vars = {}
        rows = (
            ("model_dir", "Папка с моделью:", DEF_MODEL_DIR, True,
             "Папка Strata с оригинальной моделью (Heretic UD-IQ4_XS или NVIDIA FP4-Local); "
             "файл для слияния определится автоматически"),
            ("lora", "LoRA (GGUF):", DEF_LORA, True,
             "LoRA, меняющая только output.weight (архитектура qwen4exp)"),
            ("result_dir", "Папка для результата:", DEF_RESULT_DIR, True,
             "Сюда будет положен слитый файл <имя модели>-<суффикс>.gguf"),
            ("suffix", "Суффикс результата:", DEF_SUFFIX, False,
             "Имя результата: <имя модели>-<суффикс>.gguf (например rufix); если суффикс уже в имени — не дублируется"),
            ("label", "Название сборки:", DEF_LABEL, False,
             "Отображаемое имя Custom-версии в Strata и general.name в GGUF (патч после слияния); можно вставить из буфера (Ctrl+V или правая кнопка)"),
        )
        for i, (key, label, default, browse, tip) in enumerate(rows):
            ttk.Label(frm, text=label).grid(row=i * 2, column=0, sticky="w", padx=(8, 4), pady=(3, 0))
            v = tk.StringVar(value=default)
            self.vars[key] = v
            e = tk.Entry(frm, textvariable=v)
            e.grid(row=i * 2, column=1, sticky="ew", padx=4, pady=(3, 0))
            self._bind_entry(e)
            if browse:
                ttk.Button(frm, text="Обзор…", width=8,
                           command=lambda k=key: self._browse(k)).grid(row=i * 2, column=2, padx=(4, 8), pady=(3, 0))
            ttk.Label(frm, text=tip, foreground="#666").grid(row=i * 2 + 1, column=1, sticky="w", padx=4)
        # определённый файл
        self.target_var = tk.StringVar(value="файл для слияния: — (определяется…)")
        ttk.Label(frm, textvariable=self.target_var, foreground="#0a0",
                  wraplength=760, justify="left").grid(row=len(rows) * 2, column=0, columnspan=3,
                                                       sticky="w", padx=8, pady=(6, 4))

        # --- опции ---
        opt = ttk.Frame(self.root)
        opt.pack(fill="x", **pad)
        self.force = tk.BooleanVar(value=False)
        self.auto_pack = tk.BooleanVar(value=False)
        self.auto_mtp = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt, text="Перезаписывать результат, если уже существует",
                        variable=self.force).pack(side="left", padx=8)
        ttk.Checkbutton(opt, text="После слияния сразу упаковать в Strata (package_ui)",
                        variable=self.auto_pack).pack(side="left", padx=8)
        ttk.Checkbutton(opt, text="Собирать MTP-черновик при упаковке, если его нет (~1.7 ГБ)",
                        variable=self.auto_mtp).pack(side="left", padx=8)

        # --- кнопки ---
        btns = ttk.Frame(self.root)
        btns.pack(fill="x", **pad)
        self.b_inspect = ttk.Button(btns, text="1. Проверить", command=self.cmd_inspect)
        self.b_merge = ttk.Button(btns, text="2. Выполнить слияние", command=self.cmd_merge)
        self.b_verify = ttk.Button(btns, text="3. Проверить результат", command=self.cmd_verify)
        self.b_pack = ttk.Button(btns, text="4. Упаковать в Strata", command=self.cmd_package)
        self.b_cancel = ttk.Button(btns, text="Отмена", command=self.cmd_cancel, state="disabled")
        for b in (self.b_inspect, self.b_merge, self.b_verify, self.b_pack):
            b.pack(side="left", padx=4)
        self.b_cancel.pack(side="right", padx=4)

        # --- прогресс ---
        prog = ttk.Frame(self.root)
        prog.pack(fill="x", **pad)
        self.progress = ttk.Progressbar(prog, mode="determinate", maximum=100.0)
        self.progress.pack(side="left", fill="x", expand=True)
        self.status = ttk.Label(prog, text="Готов.", width=52, anchor="w")
        self.status.pack(side="left", padx=(8, 0))

        # --- лог ---
        logfrm = ttk.LabelFrame(self.root, text="Журнал")
        logfrm.pack(fill="both", expand=True, **pad)
        self.log = ScrolledText(logfrm, height=20, wrap="none", state="disabled",
                                font=("Consolas", 9), background="#1e1e1e", foreground="#d4d4d4",
                                insertbackground="#d4d4d4")
        self.log.pack(fill="both", expand=True, padx=4, pady=4)
        self.log.tag_configure("err", foreground="#f48771")
        self.log.tag_configure("ok", foreground="#89d185")

    def _bind_entry(self, e: tk.Entry) -> None:
        """Контекстное меню и гарантированная вставка из буфера для поля ввода."""
        def paste(_=None):
            e.event_generate("<<Paste>>")
        def copy(_=None):
            e.event_generate("<<Copy>>")
        def cut(_=None):
            e.event_generate("<<Cut>>")
        def select_all(_=None):
            e.select_range(0, "end")
            e.icursor("end")
        # явные привязки: Ctrl+V / Ctrl+C / Ctrl+X (в т.ч. с Shift)
        e.bind("<Control-v>", paste)
        e.bind("<Control-V>", paste)
        e.bind("<Control-c>", copy)
        e.bind("<Control-C>", copy)
        e.bind("<Control-x>", cut)
        e.bind("<Control-X>", cut)
        # правая кнопка мыши (и Ctrl+клик) — меню с «Вставить» и т.д.
        def show_menu(ev):
            e.focus_set()
            m = tk.Menu(self.root, tearoff=0)
            m.add_command(label="Вставить", command=paste)
            m.add_command(label="Копировать", command=copy)
            m.add_command(label="Вырезать", command=cut)
            m.add_separator()
            m.add_command(label="Выделить всё", command=select_all)
            try:
                m.tk_popup(ev.x_root, ev.y_root)
            finally:
                m.grab_release()
        e.bind("<Button-3>", show_menu)
        e.bind("<Control-Button-1>", show_menu)

    def _browse(self, key: str) -> None:
        v = self.vars[key]
        cur = v.get()
        if key == "lora":
            path = filedialog.askopenfilename(title="Выберите файл LoRA",
                                              initialfile=Path(cur).name if cur else None,
                                              filetypes=[("GGUF", "*.gguf"), ("Все файлы", "*.*")])
        elif key in ("model_dir", "result_dir"):
            path = filedialog.askdirectory(title="Выберите папку", initialdir=cur or None)
        else:
            return
        if path:
            v.set(path)
            if key == "model_dir":
                self.detect_target()

    # ------------------------------------------------------- определение файла слияния
    def detect_target(self) -> "Path | None":
        """Ищет в папке модели файл, в который можно влить LoRA (приоритет: trunk-вью, сплит-1)."""
        import merge_ru_fix as mrf
        model_dir = Path(self.vars["model_dir"].get().strip('"'))
        lora = Path(self.vars["lora"].get().strip('"'))
        sig = (str(model_dir), str(lora))
        self.target = None
        self._target_sig = sig
        if not model_dir.is_dir():
            self.target_var.set("файл для слияния: папка модели не найдена")
            return None
        cands = []
        for p in sorted(model_dir.glob("*.gguf")):
            low = p.name.lower()
            if low.startswith("mmproj") or low.endswith((".tmp", ".part")):
                continue
            try:
                if lora.is_file() and p.resolve() == lora.resolve():
                    continue
            except OSError:
                pass
            prepared = p.with_name(p.name + ".prepared.json").is_file()
            done = p.with_name(p.name + ".done").is_file()
            score = 3 if prepared else (2 if (SPLIT_RE.search(p.name) and done) else 1)
            cands.append((score, p.name, p))
        cands.sort(key=lambda t: (-t[0], t[1]))
        skipped = []
        for score, name, p in cands:
            try:
                mrf.validate_merge_inputs(p, lora, require_output_only=True)
            except Exception as e:
                skipped.append(f"{name}: {e}")
                continue
            self.target = p
            self.target_var.set(f"файл для слияния: {p}  (определено автоматически)")
            self._append_log(f"Определён файл для слияния: {p}\n")
            return p
        self.target_var.set("файл для слияния: не найден совместимый файл в папке модели")
        for s in skipped:
            self._append_log(f"  пропуск: {s}\n")
        return None

    def ensure_target(self) -> "Path | None":
        """Кэшированное определение: заново ищет, если папка/LoRA изменились или файла нет."""
        sig = (self.vars["model_dir"].get(), self.vars["lora"].get())
        if self.target is None or self._target_sig != sig or not self.target.is_file():
            return self.detect_target()
        return self.target

    def derive_out(self, target: Path) -> Path:
        """Имя результата: <имя модели>-<суффикс>.gguf. Если суффикс уже в конце имени модели —
        не дублируем (dense-rufix + rufix -> dense-rufix.gguf, а не dense-rufix-rufix.gguf)."""
        result_dir = Path(self.vars["result_dir"].get().strip('"'))
        suffix = self.vars.get("suffix")
        suffix = (suffix.get().strip().strip("-") if suffix is not None else "") or DEF_SUFFIX
        stem = target.stem
        if stem.lower().endswith("-" + suffix.lower()):
            name = stem + ".gguf"
        else:
            name = f"{stem}-{suffix}.gguf"
        return result_dir / name

    def copy_split_peers(self, target: Path) -> None:
        """Если слитый файл — часть сплита (*-0000N-of-M.gguf), докинуть в папку результата
        все её соседние части (неизменённые) — hardlink'ом, 0 байт сверху."""
        m = SPLIT_PART_RE.match(target.name)
        result_dir = self.derive_out(target).parent
        if not m:
            return  # не сплит (trunk-вью и т.п.) — соседних частей нет
        base, n, total = m.group("base"), int(m.group("n")), int(m.group("total"))
        peers = []
        for p in sorted(target.parent.glob("*.gguf")):
            pm = SPLIT_PART_RE.match(p.name)
            if pm and pm.group("base") == base and int(pm.group("n")) != n and p.is_file():
                peers.append(p)
        if not peers:
            return
        self._append_log(f"\nПеренос соседних частей сплита в {result_dir}:")
        result_dir.mkdir(parents=True, exist_ok=True)
        for p in peers:
            try:
                how = _link_or_copy(p, result_dir / p.name)
                self._append_log(f"  {how:8} {p.name} ({p.stat().st_size / 1e9:.2f} GB)")
            except Exception as e:
                self._append_log(f"  ОШИБКА {p.name}: {e}\n", "err")
        self._append_log(f"Готово: в папке результата теперь все {total} частей модели "
                         "(слитая + неизменённые).\n", "ok")

    # --------------------------------------------------------------- запуск процессов
    def _set_running(self, running: bool) -> None:
        self.running = running
        state = "disabled" if running else "normal"
        for b in (self.b_inspect, self.b_merge, self.b_verify, self.b_pack):
            b.configure(state=state)
        self.b_cancel.configure(state="normal" if running else "disabled")

    def _start(self, title: str, args: list, track_progress: bool) -> None:
        if self.running:
            return
        self._append_log(f"\n=== {title} ===\n$ {' '.join(repr(a) if ' ' in a else a for a in args)}\n")
        self._set_running(True)
        self.status.configure(text=title)
        if track_progress:
            self.progress.configure(value=0)

        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self.proc = subprocess.Popen(
                args, cwd=str(HERE), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=flags,
            )
        except Exception as e:
            self._set_running(False)
            self._append_log(f"ОШИБКА запуска: {e}\n", "err")
            messagebox.showerror("Ошибка", f"Не удалось запустить процесс:\n{e}")
            return
        threading.Thread(target=self._reader, args=(title,), daemon=True).start()

    def _reader(self, title: str) -> None:
        rc = None
        try:
            assert self.proc is not None and self.proc.stdout is not None
            for line in self.proc.stdout:
                self.q.put(("log", line.rstrip("\n")))
        finally:
            try:
                rc = self.proc.wait()
            except Exception:
                rc = -1
            self.q.put(("done", (title, rc)))

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self._on_log_line(payload)
                elif kind == "done":
                    self._on_done(*payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _on_log_line(self, line: str) -> None:
        m = PROG_RE.search(line)
        if m:
            pct = float(m.group(2))
            self.progress.configure(value=pct)
            self.status.configure(text=f"{m.group(1)}: {pct:.1f}% — {m.group(3).strip()} — ETA {m.group(4)}")
        else:
            mv = VPROG_RE.search(line)
            if mv:
                pct = float(mv.group(1))
                self.progress.configure(value=pct)
                self.status.configure(text=f"verify: {pct:.1f}% — прошло {mv.group(2)}")
        if not line.strip():
            return  # пустая строка (затирание \r-строки скриптом) — в журнал не пишем
        self._append_log(line)

    def _on_done(self, title: str, rc: int) -> None:
        self.proc = None
        self._set_running(False)
        if rc == 0:
            self._append_log(f"--- {title}: готово (код 0) ---\n", "ok")
            self.status.configure(text=f"{title}: готово")
            if title == "Слияние LoRA в модель" and self._last_merge_target is not None:
                self.copy_split_peers(self._last_merge_target)
                self._after_merge()
            elif title == "Патч general.name" and self._pack_after:
                self._pack_after = False
                self._append_log("\nАвто-упаковка (галочка «После слияния сразу упаковать в Strata»)\n")
                self.cmd_package()
        else:
            self._pack_after = False
            self._append_log(f"--- {title}: ЗАВЕРШЕНО С ОШИБКОЙ (код {rc}) ---\n", "err")
            self.status.configure(text=f"{title}: ошибка, код {rc}", foreground="#c00")
            self.root.after(50, lambda: self.status.configure(foreground="#000"))

    def _after_merge(self) -> None:
        """После успешного слияния: патч general.name именем сборки; затем (если стоит галочка) упаковка."""
        out = self.derive_out(self._last_merge_target)
        label = self.vars["label"].get().strip()
        if out.is_file() and label:
            self._start("Патч general.name",
                        [self._py(), str(HERE / "merge_ru_fix.py"), "name",
                         "--model", str(out), "--name", label],
                        track_progress=False)
        elif self._pack_after:
            self._pack_after = False
            self._append_log("\nАвто-упаковка (галочка «После слияния сразу упаковать в Strata»)\n")
            self.cmd_package()

    def _append_log(self, text: str, tag: str | None = None) -> None:
        # виджет Text создаёт перенос только по \n; прогресс-скрипты пишут через \r,
        # поэтому гарантируем завершающий \n у каждой вставляемой строки
        if text and not text.endswith("\n"):
            text += "\n"
        self.log.configure(state="normal")
        if tag:
            self.log.insert("end", text, tag)
        else:
            self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")
        try:
            print(text.rstrip("\n"), flush=True)
        except Exception:
            pass

    # ------------------------------------------------------------------- команды
    def _common(self) -> tuple | None:
        """Проверяет входные данные и определяет файл слияния. Возвращает (model_dir, lora, target)."""
        model_dir = Path(self.vars["model_dir"].get().strip('"'))
        lora = Path(self.vars["lora"].get().strip('"'))
        if not model_dir.is_dir():
            messagebox.showerror("Ошибка", f"Папка модели не найдена:\n{model_dir}")
            return None
        if not lora.is_file():
            messagebox.showerror("Ошибка", f"Файл LoRA не найден:\n{lora}")
            return None
        target = self.ensure_target()
        if target is None:
            messagebox.showerror(
                "Ошибка",
                "В папке модели не найден файл, совместимый с этой LoRA.\n"
                "Нужен GGUF с отдельным output.weight типа Q6_K или Q8_0 (trunk-вью, сплит-1\n"
                "или dense*.gguf NVIDIA FP4-Local), а LoRA должна нацеливаться только на\n"
                "output.weight. См. журнал для подробностей.")
            return None
        return model_dir, lora, target

    def _py(self) -> str:
        return sys.executable or "python"

    def cmd_inspect(self) -> None:
        c = self._common()
        if not c:
            return
        _, lora, target = c
        self._start("Проверка входных данных",
                    [self._py(), str(HERE / "merge_ru_fix.py"), "inspect",
                     "--model", str(target), "--lora", str(lora)],
                    track_progress=False)

    def cmd_merge(self) -> None:
        c = self._common()
        if not c:
            return
        _, lora, target = c
        out = self.derive_out(target)
        if out.exists() and not self.force.get():
            if not messagebox.askyesno(
                    "Файл уже существует",
                    f"{out} уже существует.\n\nДа — перезаписать (force).\nНет — отменить."):
                return
        args = [self._py(), str(HERE / "merge_ru_fix.py"), "merge",
                "--model", str(target), "--lora", str(lora), "--out", str(out)]
        if self.force.get():
            args.append("--force")
        self._start("Слияние LoRA в модель", args, track_progress=True)
        self._pack_after = self.auto_pack.get()
        self._last_merge_target = target   # для переноса соседних частей сплита после слияния

    def cmd_verify(self) -> None:
        c = self._common()
        if not c:
            return
        _, lora, target = c
        out = self.derive_out(target)
        if not out.is_file():
            messagebox.showerror("Ошибка", f"Файл результата не найден:\n{out}\nСначала выполните слияние.")
            return
        self._start("Проверка результата слияния",
                    [self._py(), str(HERE / "merge_ru_fix.py"), "verify",
                     "--original", str(target), "--merged", str(out), "--lora", str(lora)],
                    track_progress=False)

    def cmd_package(self) -> None:
        model_dir = Path(self.vars["model_dir"].get().strip('"'))
        lora = Path(self.vars["lora"].get().strip('"'))
        result_dir = Path(self.vars["result_dir"].get().strip('"'))
        label = self.vars["label"].get().strip() or DEF_LABEL
        if not model_dir.is_dir():
            messagebox.showerror("Ошибка", f"Папка модели не найдена:\n{model_dir}")
            return
        if not lora.is_file():
            messagebox.showerror("Ошибка", f"Файл LoRA не найден:\n{lora}")
            return
        args = [self._py(), str(HERE / "package_ui.py"),
                "--model-dir", str(model_dir), "--lora", str(lora),
                "--result-dir", str(result_dir), "--label", label]
        if not self.auto_mtp.get():
            args.append("--no-mtp-build")
        if self.target is not None and self.target.is_file():
            args += ["--merged", str(self.derive_out(self.target))]
        self._start("Упаковка в Strata (Custom-сборка + бэкап)", args, track_progress=False)

    def cmd_cancel(self) -> None:
        if self.proc and self.proc.poll() is None:
            self._append_log("\nОтменено пользователем — останавливаю процесс…\n", "err")
            try:
                self.proc.terminate()
            except Exception:
                pass

    def _on_close(self) -> None:
        if self.running:
            if not messagebox.askyesno("Выход", "Идёт операция. Остановить её и выйти?"):
                return
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    try:
        LoraGUI().run()
    except Exception:
        # под pythonw консоли нет — показываем ошибку в диалоге и пишем в файл
        import tempfile
        import traceback
        tb = traceback.format_exc()
        try:
            (Path(tempfile.gettempdir()) / "lora_injector_error.log").write_text(tb, encoding="utf-8")
        except Exception:
            pass
        try:
            r = tk.Tk()
            r.withdraw()
            messagebox.showerror("LoRA Injector — ошибка запуска",
                                 "Не удалось запустить приложение.\nПодробности: "
                                 + str(Path(tempfile.gettempdir()) / "lora_injector_error.log"))
            r.destroy()
        except Exception:
            pass
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
