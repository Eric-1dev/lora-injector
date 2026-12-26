#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
package_ui.py — make a merged (LoRA-fixed) Qwen4 model a first-class "Custom" build of the
Strata *app* (UI), self-contained, and keep a zero-cost backup of the original model files.

Поддерживает две раскладки модели:
  * Heretic / UD-IQ4_XS: trunk-вью или сплит, официальный пак в D:\StrataModels\packs\<tag>;
  * NVIDIA FP4-Local: один плотный dense*.gguf (output.weight Q8_0), пак внутри папки модели
    (<model_dir>\pack, 17+ ГБ — хадлинкуется, не копируется), PLE-шард ple-nvfp4.gguf;
    шаблоном конфига служит уже установленный custom-конфиг этой же модели.

Универсальная версия: все пути передаются аргументами (их подставляет GUI) либо берутся по
умолчанию из старой Russian-Fix раскладки:

  --model-dir PATH    папка с файлами оригинальной модели (напр. D:\StrataModels\models\nvidia-fp4-local-rufix)
  --lora PATH         файл LoRA
  --result-dir PATH   папка с готовой (слитой) моделью; по умолчанию — единственный *.gguf там
  --merged PATH       явный путь к слитому файлу (иначе ищется в --result-dir)
  --label STR         отображаемое имя Custom-сборки (по умолчанию "Russian-Fix")
  --family STR        base_family для конфига (иначе определяется по базовому конфигу)
  --base-model STR    base_model (иначе выводится из имени файла оригинала, напр. "UD-IQ4_XS")
  --check             только доложить, что есть (ничего не писать)

Что производится:
  1. <result-dir>\                    самодостаточная папка фикшенной модели:
       merged GGUF (отличающийся файл) + hard links на общие компоненты оригинала
       (PLE-шард, mmproj, expert profile, mtp-rt\) — 0 байт сверху, выживают при удалении оригинала;
  2. D:\StrataModels\packs\<tag>\     пак сборки (hardlink'и файлов официального пака — 0 байт);
  3. <install>\strata-<tag>.json + run-<tag>.bat — конфиг Custom-сборки (custom=true,
       display_name, base_family, base_model, custom_bytes), приложение показывает модель
       в семействе как версию с бейджем Custom;
  4. D:\StrataModels\backup\<папка модели>-original\  бэкап оригинала для перепаковки
       (hard links + пак + README).

Если модель не установлена в Strata (нет ни официального, ни custom-конфига, ссылающегося на
--model-dir), упаковка невозможна и скрипт сообщит об этом — сначала установите модель в
приложении (Models → Use local model files), затем повторите.

Usage:
  python package_ui.py --model-dir D:\StrataModels\models\nvidia-fp4-local-rufix --lora qwen4-35b-a3b-ru-fix.gguf --result-dir ...\nvidia-fp4-local-lora --label "My-Adapter"
  python package_ui.py --check
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---- значения по умолчанию (старая Russian-Fix раскладка; GUI передаёт свои пути) ----
DATA = Path(r"D:\StrataModels")
DEF_MODEL_DIR = DATA / "models" / "qwen4-35b-a3b"
DEF_LORA = HERE / "qwen4-35b-a3b-ru-fix.gguf"
DEF_RESULT_DIR = DATA / "models" / "qwen4-35b-a3b-rufix"
DEF_LABEL = "Russian-Fix"
INSTALL = Path(r"C:\Users\Eric\AppData\Local\Strata\install")
STRATA_ROOT = INSTALL.parent

# теги семейств — копия FAMILY_TAGS из Strata control\strata_control\custom_models.py
FAMILY_TAGS = {"qwen": "", "swift": "swift-", "coder": "coder-", "unsloth": "unsloth-", "gyro": "gyro-",
               "qwen36": "qwen36-", "ornith": "ornith-1.5-35b-a3b-", "hy4-flash": "hy4-flash-",
               "inkling-2-mini": "inkling-2-mini-", "ling-3.2-air": "ling-3.2-air-",
               "qwen4-35b-a3b": "qwen4-35b-a3b-", "nemochonk": "nemochonk-"}
# старые вручную сделанные конфиги (показывались второй записью без бейджа Custom) — гасим
OLD_CONFIG = INSTALL / "strata-qwen4-35b-a3b-ud-iq4_xs-rufix.json"
OLD_BAT = INSTALL / "run-qwen4-35b-a3b-ud-iq4_xs-rufix.bat"


def say(msg: str = "") -> None:
    print(msg, flush=True)


def die(msg: str, code: int = 1) -> None:
    say(f"ERROR: {msg}")
    raise SystemExit(code)


def slug(text: object) -> str:
    """Копия slug() из Strata custom_models.py: нижний регистр, a-z 0-9 и дефисы, <=40 симв."""
    norm = unicodedata.normalize("NFKD", str(text if text is not None else "")).encode("ascii", "ignore").decode("ascii").lower()
    out = re.sub(r"[^a-z0-9]+", "-", norm).strip("-")[:40].strip("-")
    return out or "build"


def fmt(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def link_or_copy(src: Path, dst: Path) -> str:
    """Hard link src -> dst (same NTFS volume: no extra space), else copy. Never overwrites a different file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(str(src))
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return "exists"
        raise FileExistsError(f"{dst} exists with another size")
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def link_tree(src_dir: Path, dst_dir: Path) -> list:
    out = []
    for p in sorted(src_dir.iterdir()):
        if p.is_file():
            out.append((p.name, link_or_copy(p, dst_dir / p.name)))
    return out


# -------------------------------------------------------------------------------- поиск файлов
def find_merged(result_dir: Path, merged_arg: str | None) -> Path:
    if merged_arg:
        p = Path(merged_arg)
        if not p.is_file():
            die(f"merged file not found: {p}")
        return p
    if not result_dir.is_dir():
        die(f"result dir not found: {result_dir} (слитый файл должен лежать там)")
    # общие компоненты (mmproj/ple-шард/части сплита) в папке результата не считаем слитым файлом
    skip = ("mmproj", "ple-")
    g = [p for p in sorted(result_dir.glob("*.gguf"))
         if not p.name.lower().startswith(skip)
         and not re.search(r"-0000\d+-of-\d+\.gguf$", p.name, re.IGNORECASE)
         and not p.name.lower().endswith((".tmp", ".part"))]
    if not g:
        die(f"no merged GGUF in {result_dir} (сначала выполните слияние)")
    if len(g) > 1:
        rufix = [p for p in g if "rufix" in p.name.lower()]
        if len(rufix) == 1:
            return rufix[0]
        die("multiple GGUF in result dir, pass --merged: " + ", ".join(p.name for p in g))
    return g[0]


def find_original(model_dir: Path) -> "Path | None":
    """Оригинальный файл модели в папке: приоритет trunk-вью, затем сплит-1, затем dense*.gguf
    (NVIDIA FP4-Local), затем самый большой остальной GGUF (mmproj/ple-шард исключаются)."""
    trunks = [p for p in sorted(model_dir.glob("trunk*.gguf")) if p.with_name(p.name + ".prepared.json").is_file()]
    if trunks:
        return trunks[0]
    splits = [p for p in sorted(model_dir.glob("*-00001-of-*.gguf")) if p.with_name(p.name + ".done").is_file()]
    if splits:
        return splits[0]
    g = [p for p in model_dir.glob("*.gguf")
         if not p.name.lower().startswith(("mmproj", "ple-")) and not p.name.lower().endswith((".tmp", ".part"))]
    if not g:
        return None
    dense = [p for p in g if p.name.lower().startswith("dense")]
    if dense:
        return max(dense, key=lambda p: p.stat().st_size)
    return max(g, key=lambda p: p.stat().st_size)


def find_shared(model_dir: Path, result_dir: "Path | None" = None) -> list:
    """Общие компоненты для hard-link'ов: PLE-шард (в т.ч. ple-nvfp4.gguf), mmproj, expert profile.
    Ищется в папке оригинала и (если задана) в папке результата — по имени, без дублей."""
    out: list = []
    seen: set = set()
    dirs = [d for d in (model_dir, result_dir) if d is not None and d.is_dir()]
    for pat in ("*-00002-of-*.gguf", "mmproj*.gguf", "ple-*.gguf", "expert-profile*.bin"):
        for d in dirs:
            hits = sorted(d.glob(pat))
            if hits and hits[0].name not in seen:
                seen.add(hits[0].name)
                out.append(hits[0])
    return out


def find_base_config(install: Path, model_dir: Path) -> "Path | None":
    """Официальный run-конфиг Strata, у которого --native/--pack и т.п. указывают в папку модели.
    Если такого нет (модель скачана вручную, не через приложение) — любой официальный
    конфиг семейства qwen4-35b-a3b как шаблон (пути будут переписаны при упаковке).

    Для перепакета уже установленной Custom-сборки (напр. NVIDIA FP4-Local, у которой нет
    официального конфига) шаблоном служит её собственный custom-конфиг, ссылающийся в папку
    модели: новый конфиг пишется под новым тегом, оригинальный не трогается."""
    mroot = str(model_dir)
    try:
        mroot = str(model_dir.resolve())
    except OSError:
        pass
    path_flags = ("--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile", "--pack")

    def points_into(cfg: dict) -> bool:
        args = cfg.get("args") or []
        for i, a in enumerate(args):
            if a in path_flags and i + 1 < len(args):
                v = str(args[i + 1])
                try:
                    if os.path.realpath(v).startswith(mroot + os.sep):
                        return True
                except OSError:
                    pass
        return False

    fallback = None
    for cfg_path in sorted(install.glob("strata-*.json")):
        if ".bak" in cfg_path.name:
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(cfg, dict) or cfg.get("custom") is True:
            continue  # первый проход: нужен официальный, не custom-сборка
        if points_into(cfg):
            return cfg_path
        if fallback is None and "qwen4-35b-a3b" in cfg_path.stem:
            fallback = cfg_path
    # второй проход: custom-конфиг, указывающий в папку модели (шаблон перепакета, напр. NVIDIA FP4)
    for cfg_path in sorted(install.glob("strata-*.json")):
        if ".bak" in cfg_path.name:
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(cfg, dict) and points_into(cfg):
            return cfg_path
    if fallback is None:
        # совсем нет официального конфига — любой конфиг семейства как последний шаблон
        for cfg_path in sorted(install.glob("strata-qwen4-35b-a3b-*.json")):
            if ".bak" not in cfg_path.name:
                fallback = cfg_path
                break
    return fallback


def family_from_tag(tag: str) -> str:
    """Семейство по тегу run-конфига (strata-<tag>.json): самое длинное совпадение префикса."""
    best, best_len = "", 0
    for fam, prefix in FAMILY_TAGS.items():
        if prefix and tag.startswith(prefix) and len(prefix) > best_len:
            best, best_len = fam, len(prefix)
    return best


def base_model_from_name(p: "Path | None") -> str:
    """Квант из имени файла оригинала: trunk40-UD-IQ4_XS.gguf -> UD-IQ4_XS."""
    if p is None:
        return ""
    m = re.search(r"(UD-[A-Za-z0-9_]+)", p.name)
    return m.group(1) if m else ""


def fix_args(args: list, mapping: dict) -> tuple:
    out, n = [], 0
    i = 0
    while i < len(args):
        a = args[i]
        if a in mapping and i + 1 < len(args):
            out.append(a)
            out.append(str(mapping[a]))
            i += 2
            n += 1
        else:
            out.append(a)
            i += 1
    return out, n


# -------------------------------------------------------------------------------- шаги
def build_result_folder(merged: Path, result_dir: Path, shared: list, mtp: "Path | None",
                        original: "Path | None") -> None:
    say("== 1. fixed model folder (self-contained) ==")
    result_dir.mkdir(parents=True, exist_ok=True)
    if merged.parent.resolve() != result_dir.resolve():
        say(f"  NOTE: merged file is {merged}, expected inside {result_dir}; it stays where it is")
    say(f"  merged model: {merged} ({fmt(merged.stat().st_size)})")
    if original is not None and merged.stat().st_size != original.stat().st_size:
        say(f"  WARNING: merged {fmt(merged.stat().st_size)} != original {fmt(original.stat().st_size)} "
            "(проверьте, что слияние копировало файл побайтово)")
    for src in shared:
        how = link_or_copy(src, result_dir / src.name)
        say(f"  {how:8} {src.name} -> {result_dir.name}\\")
    if mtp is not None:
        mtp_res = link_tree(mtp, result_dir / "mtp-rt")
        say(f"  mtp-rt: {len(mtp_res)} files ({', '.join(sorted({h for _, h in mtp_res}))})")
    else:
        say("  mtp-rt: нет в папке оригинала — пропуск")


def build_pack(official_pack: Path, custom_pack: Path) -> None:
    say("== 2. pack for the custom build ==")
    if not official_pack.is_dir():
        die(f"official pack not found: {official_pack}")
    # каждый файл — hardlink (тот же том NTFS: 0 байт сверху; данные выживают при удалении оригинала),
    # копия — только если hardlink не удался. Идемпотентно: существующие файлы того же размера «exists».
    n_hl = n_cp = n_ex = 0
    for f in sorted(official_pack.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(official_pack)
        how = link_or_copy(f, custom_pack / rel)
        n_hl += how == "hardlink"
        n_cp += how == "copy"
        n_ex += how == "exists"
    say(f"  {custom_pack}: {n_hl} hardlink, {n_cp} copy, {n_ex} exists")
    n = sum(1 for _ in custom_pack.rglob("*"))
    say(f"  files in pack: {n}")


def build_config(install: Path, base_cfg_path: Path, custom_pack: Path, merged: Path, result_dir: Path,
                 shared: list, mtp: "Path | None", label: str, family: str, base_model: str,
                 tag: str, port: int = 8080, trunk: "Path | None" = None) -> Path:
    say("== 3. Strata app config (custom build) ==")
    native = trunk if trunk is not None else merged
    cfg = json.loads(base_cfg_path.read_text(encoding="utf-8-sig"))
    mmproj = next((p for p in shared if p.name.lower().startswith("mmproj")), None)
    profile = next((p for p in shared if p.name.lower().startswith("expert-profile")), None)
    ple = next((p for p in shared if p not in (mmproj, profile) and p.suffix.lower() == ".gguf"), None)
    mapping = {
        "--pack": custom_pack,
        "--native": native,
        "--native-dense-gguf": native,
    }
    if ple is not None and (result_dir / ple.name).exists():
        mapping["--ple-gguf"] = result_dir / ple.name
    if profile is not None and (result_dir / profile.name).exists():
        mapping["--expert-profile"] = result_dir / profile.name
    new_args, n1 = fix_args(cfg.get("args") or [], mapping)
    cfg["args"] = new_args
    if cfg.get("args_written") is not None:
        cfg["args_written"], n2 = fix_args(cfg.get("args_written") or [], mapping)
    else:
        n2 = None
    cfg["model_name"] = tag
    cfg["tokenizer"] = str(custom_pack / "tokenizer")
    cfg["log"] = str(install / f"strata-{tag}.log")
    if isinstance(cfg.get("vision"), dict):
        v = cfg["vision"]
        if mmproj is not None and (result_dir / mmproj.name).exists():
            v["mmproj"] = str(result_dir / mmproj.name)
        v["model"] = str(merged)
    if mtp is not None and (result_dir / "mtp-rt").is_dir():
        cfg["qwen4_mtp"] = str(result_dir / "mtp-rt")
        if not cfg.get("drafting"):
            cfg["drafting"] = "mtp"
    # fields custom_models.run_fields() writes for a custom build
    cfg["custom"] = True
    cfg["display_name"] = label
    cfg["base_family"] = family
    cfg["base_model"] = base_model
    cfg["custom_bytes"] = native.stat().st_size
    cfg.pop("custom_source", None)       # no standard-format source to re-run setup from

    custom_config = install / f"strata-{tag}.json"
    custom_config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"  wrote {custom_config}")
    say(f"  args patched: {n1}, args_written patched: {n2}; args == args_written: {cfg['args'] == cfg.get('args_written')}")
    for flag in mapping:
        if flag in cfg["args"]:
            say(f"    {flag:20} -> {cfg['args'][cfg['args'].index(flag) + 1]}")

    # launcher .bat (same pattern Strata setup writes)
    control = STRATA_ROOT / "components" / "control" / "0.1.95"
    py = control / "python" / "python.exe"
    server = control / "serve" / "server.py"
    if not py.is_file():
        control = STRATA_ROOT.parent / "Programs" / "Strata" / "control"
        py, server = control / "python" / "python.exe", control / "serve" / "server.py"
    lines = [
        "@echo off",
        "chcp 65001 >nul",
        f'title Strata custom build: {label}',
        f'cd /d "{control}"',
        f'"{py}" "{server}" "--engine" "strata" "--config" "{custom_config}" "--port" "{port}" "--open"',
        "if errorlevel 1 pause",
        "",
    ]
    custom_bat = install / f"run-{tag}.bat"
    custom_bat.write_text("\r\n".join(lines), encoding="utf-8")
    say(f"  wrote {custom_bat}")

    # старые вручную сделанные конфиги Official-имени — гасим (иначе вторая запись без бейджа)
    for old in (OLD_CONFIG, OLD_BAT):
        if old.exists():
            old.unlink()
            say(f"  removed old {old.name}")
    return custom_config


def build_backup(model_dir: Path, original: "Path | None", shared: list, mtp: "Path | None",
                 lora: Path, base_cfg_path: Path, official_pack: Path, backup: Path) -> None:
    say("== 4. backup of the original model (for re-packing) ==")
    backup.mkdir(parents=True, exist_ok=True)
    items = [p for p in ([original] if original else []) + shared + [lora] if p is not None]
    for src in items:
        how = link_or_copy(src, backup / src.name)
        say(f"  {how:8} {src.name}")
    # метки готовности и исходный конфиг для ссылки
    for src in ([original] if original else []) + shared:
        for extra in (Path(str(src) + ".done"), Path(str(src) + ".prepared.json")):
            if extra.is_file():
                link_or_copy(extra, backup / extra.name)
    if base_cfg_path.is_file():
        link_or_copy(base_cfg_path, backup / base_cfg_path.name)
    if mtp is not None:
        link_tree(mtp, backup / "mtp-rt")
    if not (backup / "pack" / "dense.bin").is_file():
        n_hl = n_cp = 0
        for f in sorted(official_pack.rglob("*")):
            if not f.is_file():
                continue
            how = link_or_copy(f, backup / "pack" / f.relative_to(official_pack))
            n_hl += how == "hardlink"
            n_cp += how == "copy"
        say(f"  pack\\: {n_hl} hardlink, {n_cp} copy")
    else:
        say(f"  exists  pack\\")
    readme = backup / "README.txt"
    readme.write_text(
        "Backup of the ORIGINAL model + shared components, for re-packing.\n"
        "================================================================\n"
        "Big files here are NTFS hard links to the live files (0 extra disk space). They keep the data\n"
        "even if the live copy is deleted; do not edit them in place.\n\n"
        f"Source model dir: {model_dir}\n"
        f"Contents: оригинальный файл(ы) модели, общие компоненты (PLE/mmproj/profile), mtp-rt\\,\n"
        f"  pack\\ (копия официального пака Strata), LoRA, исходный run-конфиг.\n\n"
        "How to re-pack (project folder C:\\Work\\LoRA-Injector, scripts in src\\):\n"
        "  easiest: run «Запуск GUI.bat» — pick model dir / LoRA / result dir, then\n"
        "  'Выполнить слияние' -> 'Проверить результат' -> 'Упаковать в Strata'. From the CLI:\n"
        "  1) merge + verify:\n"
        "       python src\\merge_ru_fix.py merge --model <original gguf> --lora <lora> --out <result-dir>\\<name>-rufix.gguf --force\n"
        "       python src\\merge_ru_fix.py verify --original <original gguf> --merged <merged> --lora <lora>\n"
        "  2) package for the app and refresh the backup:\n"
        "       python src\\package_ui.py --model-dir <model dir> --lora <lora> --result-dir <result dir> --label <name>\n\n"
        "To restore the original model into Strata after deleting it: copy/hard-link the files back into\n"
        f"{model_dir} (with the same names) and the pack folder, then import the dir in the app\n"
        "('Use local model files') or re-run setup.\n",
        encoding="utf-8",
    )
    say(f"  wrote {readme}")


def find_control() -> "Path | None":
    """Папка Strata control с бандловым python и tools (для qwen4_split_gguf.py и др.)."""
    for c in (STRATA_ROOT / "control", STRATA_ROOT.parent / "Programs" / "Strata" / "control"):
        if (c / "tools" / "qwen4_split_gguf.py").is_file() and (c / "python" / "python.exe").is_file():
            return c
    return None


def merged_has_blk40(merged: Path) -> bool:
    """Есть ли в слитом файле MTP-блок blk.40 (признак полного сплита, из которого собирается trunk-вью)."""
    try:
        sys.path.insert(0, str(HERE))
        import merge_ru_fix as mrf
        g = mrf.GGUFFile(merged)
        return any(t.name.startswith("blk.40.") for t in g.tensors)
    except Exception:
        return False


def trunk_name_for(merged: Path, base_model: str) -> str:
    """Имя trunk-вью: trunk40-<квант>-rufix.gguf (квант из имени оригинала/слитого файла)."""
    stem = merged.stem
    m = re.match(r"^(?P<base>.+?)(?:-(?:rufix|merge))?$", stem, re.IGNORECASE)
    core = m.group("base") if m else stem
    if core.lower().startswith("trunk"):
        return stem + ".gguf"                      # вход и так trunk-вью — имя как есть
    bm = base_model
    if not bm:
        mb = re.search(r"(UD-[A-Za-z0-9_]+)", core)
        bm = mb.group(1) if mb else ""
    suffix = "-rufix" if stem.lower().endswith("-rufix") else ""
    return f"trunk40-{bm}{suffix}.gguf" if bm else f"trunk40-{core}{suffix}.gguf"


def build_trunk(merged: Path, result_dir: Path, base_model: str) -> "Path | None":
    """Собирает trunk-вью из слитого файла штатным инструментом Strata (если его ещё нет)."""
    trunk = result_dir / trunk_name_for(merged, base_model)
    if trunk.is_file():
        say(f"== trunk-вью: {trunk.name} уже существует ==")
        return trunk
    control = find_control()
    if control is None:
        say("  WARNING: не найден Strata control (tools/qwen4_split_gguf.py) — trunk-вью не собран;")
        say("           в конфиг пойдёт слитый файл целиком")
        return None
    py = control / "python" / "python.exe"
    tool = control / "tools" / "qwen4_split_gguf.py"
    say(f"== сборка trunk-вью из {merged.name} (несколько минут, ~20 ГБ) ==")
    r = subprocess.run([str(py), str(tool), "--gguf", str(merged), "--out", str(trunk)])
    if r.returncode != 0:
        say(f"  WARNING: qwen4_split_gguf завершился с кодом {r.returncode} — trunk не собран;")
        say("           в конфиг пойдёт слитый файл целиком")
        return None
    say(f"  собран: {trunk} ({fmt(trunk.stat().st_size)})")
    return trunk


def build_mtp(result_dir: Path, family: str = "qwen4-35b-a3b") -> "Path | None":
    """Собирает MTP-черновик (mtp-rt) в папке результата штатными инструментами Strata:
    mtp_fetch (1.72 ГБ тензоров mtp.* оригинального чекпоинта) -> mtp_pack (q8_0) -> mtp_rt."""
    out = result_dir / "mtp-rt"
    if (out / "dense.bin").is_file():
        return out
    control = find_control()
    if control is None:
        say("  WARNING: не найден Strata control — MTP-черновик собрать нечем, пропускаю")
        return None
    py = control / "python" / "python.exe"
    tools = control / "tools"
    work = result_dir / "mtp-bf16"
    say(f"== MTP-черновик: скачиваю тензоры mtp.* из Qwen/{family if family != 'qwen4-35b-a3b' else 'Qwen4-35B-A3B'} (~1.7 ГБ) ==")
    steps = (
        ("скачивание тензоров", [str(py), str(tools / "mtp_fetch.py"), "fetch", "--out", str(work), "--family", family]),
        ("сверка с закреплёнными SHA-256", [str(py), str(tools / "mtp_fetch.py"), "verify", "--out", str(work), "--family", family]),
        ("упаковка (эксперты q8_0)", [str(py), str(tools / "mtp_pack.py"), "--src", str(work), "--experts", "q8_0", "--out", str(work / "mtp-q8_0.gguf")]),
        ("сборка рантайма mtp-rt", [str(py), str(tools / "mtp_rt.py"), "--gguf", str(work / "mtp-q8_0.gguf"), "--out", str(out)]),
    )
    try:
        work.mkdir(parents=True, exist_ok=True)
        for what, cmd in steps:
            say(f"  {what} ...")
            r = subprocess.run(cmd)
            if r.returncode != 0:
                say(f"  WARNING: шаг «{what}» завершился с кодом {r.returncode} — MTP остаётся выключенным")
                return None
    except OSError as e:
        say(f"  WARNING: {e} — MTP остаётся выключенным")
        return None
    # штатные штампы (как при установке): Strata считает рантайм актуальным и не пересобирает
    try:
        stamp_code = (
            "import sys; sys.path.insert(0, %r)\n"
            "from pathlib import Path\n"
            "from strata_control import prepared_files, drafter_source, qwen4_family\n"
            "rt = Path(%r)\n"
            "prepared_files.stamp(rt, 'mtp_rt')\n"
            "drafter_source.stamp(rt, drafter_source.expected(qwen4_family.GGUF_BUILD))\n"
            "print('  штампы поставлены')\n" % (str(control), str(out))
        )
        subprocess.run([str(py), "-c", stamp_code])
    except Exception:
        pass
    shutil.rmtree(work, ignore_errors=True)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    say(f"  готово: {out} ({size / 2**20:.0f} МиБ)")
    return out


def check(model_dir: Path, merged: Path, result_dir: Path, shared: list, mtp: "Path | None",
          base_cfg_path: "Path | None", custom_pack: Path, backup: Path, custom_config: "Path | None") -> int:
    ok = True
    items = [("merged", merged), ("result dir", result_dir), ("model dir", model_dir),
             ("custom pack", custom_pack / "dense.bin"), ("backup pack", backup / "pack" / "dense.bin"),
             ("base config", base_cfg_path)]
    if custom_config:
        items.append(("custom config", custom_config))
        items.append(("custom bat", custom_config.with_name(custom_config.name.replace("strata-", "run-")).with_suffix(".bat")))
    for label, p in items:
        if p is None:
            say(f"MISS {label:14} (нет)")
            ok = False
            continue
        ex = Path(p).exists()
        ok &= ex
        say(("OK   " if ex else "MISS ") + f"{label:14} {p}")
    for src in shared:
        dst = result_dir / src.name
        ex = dst.exists()
        ok &= ex
        say(("OK   " if ex else "MISS ") + f"{'shared':14} {src.name} -> {dst}")
    if custom_config is not None and custom_config.is_file():
        c = json.loads(custom_config.read_text(encoding="utf-8"))
        for k in ("custom", "display_name", "base_family", "base_model", "custom_bytes", "model_name"):
            say(f"  config.{k} = {c.get(k)!r}")
        for flag in ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile"):
            if flag in c.get("args", []):
                v = c["args"][c["args"].index(flag) + 1]
                ex = os.path.exists(v)
                ok &= ex
                say(("  OK   " if ex else "  MISS ") + f"{flag} -> {v}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Package a merged Qwen4 model as a Strata app custom build + backup the original.")
    ap.add_argument("--model-dir", type=Path, default=DEF_MODEL_DIR, help="папка с оригинальной моделью")
    ap.add_argument("--lora", type=Path, default=DEF_LORA, help="файл LoRA")
    ap.add_argument("--result-dir", type=Path, default=DEF_RESULT_DIR, help="папка со слитой моделью")
    ap.add_argument("--merged", help="явный путь к слитому GGUF (иначе ищется в --result-dir)")
    ap.add_argument("--label", default=DEF_LABEL, help="отображаемое имя Custom-сборки")
    ap.add_argument("--family", help="base_family (иначе определяется по базовому конфигу)")
    ap.add_argument("--base-model", help="base_model (иначе выводится из имени оригинала)")
    ap.add_argument("--install-dir", type=Path, default=INSTALL)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-trunk", action="store_true",
                    help="не собирать trunk-вью (в конфиг пойдёт слитый файл целиком)")
    ap.add_argument("--no-mtp-build", action="store_true",
                    help="не собирать MTP-черновик, если его нигде нет")
    ap.add_argument("--check", action="store_true", help="only report what exists")
    a = ap.parse_args(argv)

    model_dir, lora, result_dir = a.model_dir, a.lora, a.result_dir
    if not model_dir.is_dir():
        die(f"model dir not found: {model_dir}")
    if not lora.is_file():
        die(f"LoRA file not found: {lora}")

    merged = find_merged(result_dir, a.merged)
    original = find_original(model_dir)
    shared = find_shared(model_dir, result_dir)
    # MTP-черновик: папка оригинала, папка результата или путь из базового конфига
    mtp = None
    for cand in (model_dir / "mtp-rt", result_dir / "mtp-rt"):
        if cand.is_dir():
            mtp = cand
            break
    if mtp is None:
        bc = find_base_config(a.install_dir, model_dir)
        if bc is not None:
            try:
                q = json.loads(bc.read_text(encoding="utf-8-sig")).get("qwen4_mtp")
                if q and Path(q).is_dir():
                    mtp = Path(q)
            except Exception:
                pass
    if mtp is None and not a.no_mtp_build:
        mtp = build_mtp(result_dir)
    base_cfg_path = find_base_config(a.install_dir, model_dir)
    if base_cfg_path is None:
        die(f"модель не установлена в Strata: в {a.install_dir} нет run-конфига, ссылающегося на {model_dir}.\n"
            "       Установите модель в приложении (Models → Use local model files) и повторите упаковку.", code=2)
    base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8-sig"))
    official_pack = None
    args = base_cfg.get("args") or []
    for i, x in enumerate(args):
        if x == "--pack" and i + 1 < len(args):
            p = Path(str(args[i + 1]))
            if p.is_dir():
                official_pack = p
            break

    family = a.family or family_from_tag(base_cfg_path.stem[len("strata-"):])
    if not family:
        die(f"не удалось определить семейство модели по конфигу {base_cfg_path.name}; укажите --family")
    family_tag = FAMILY_TAGS[family]
    tag = f"{family_tag}custom-{slug(a.label)}"
    custom_pack = DATA / "packs" / tag
    backup = DATA / "backup" / f"{model_dir.name}-original"
    custom_config = a.install_dir / f"strata-{tag}.json"
    # защита от перезаписи чужой сборки: если конфиг с таким тегом уже есть и указывает не в наш
    # result_dir — это другая модель/сборка, нужен другой --label
    if custom_config.exists() and not a.check:
        try:
            cc = json.loads(custom_config.read_text(encoding="utf-8-sig"))
            cargs = cc.get("args") or []
            native = None
            for i, x in enumerate(cargs):
                if x in ("--native", "--native-dense-gguf") and i + 1 < len(cargs):
                    native = Path(str(cargs[i + 1]))
                    break
            rroot = str(result_dir.resolve())
            if native is None or not str(native.resolve()).startswith(rroot + os.sep):
                die(f"конфиг {custom_config.name} уже занят другой сборкой (указывает на {native});\n"
                    f"       укажите другой --label (тег конфига = семейство + имя сборки)")
        except (OSError, ValueError) as e:
            if isinstance(e, SystemExit):
                raise
            die(f"не удалось прочитать существующий конфиг {custom_config.name}: {e}")

    if a.check:
        return check(model_dir, merged, result_dir, shared, mtp, base_cfg_path, custom_pack, backup, custom_config)

    build_result_folder(merged, result_dir, shared, mtp, original)
    trunk = None
    if not a.no_trunk and merged_has_blk40(merged):
        trunk = build_trunk(merged, result_dir, a.base_model or base_model_from_name(original))
    if official_pack is None:
        # официального пака нет (например, официальную модель удалили с диска) —
        # строим пак кастомной сборки сами из trunk-вью штатным iq_pack
        control = find_control()
        if control is None:
            die("не найден Strata control (tools/iq_pack.py) — пак собрать нечем")
        if trunk is None:
            die("нет ни официального пака, ни trunk-вью — соберите слияние из полного сплита")
        custom_pack.mkdir(parents=True, exist_ok=True)
        say(f"== пак {tag}: собираю из {trunk.name} (iq_pack --compat-bf16) ==")
        r = subprocess.run([str(control / "python" / "python.exe"), str(control / "tools" / "iq_pack.py"),
                            "--gguf", str(trunk), "--out", str(custom_pack), "--compat-bf16"])
        if r.returncode != 0:
            die(f"iq_pack завершился с кодом {r.returncode}")
        official_pack = custom_pack
    build_pack(official_pack, custom_pack)
    # base_model: из имени файла оригинала (UD-…); если имя неинформативно (dense-rufix.gguf у
    # NVIDIA FP4-Local) — из base_model конфига-шаблона
    base_model = a.base_model if a.base_model is not None else base_model_from_name(original)
    if not base_model:
        try:
            base_model = str(base_cfg.get("base_model") or "")
        except Exception:
            base_model = ""
    build_config(a.install_dir, base_cfg_path, custom_pack, merged, result_dir, shared, mtp,
                 a.label, family, base_model,
                 tag, a.port, trunk=trunk)
    build_backup(model_dir, original, shared, mtp, lora, base_cfg_path, official_pack, backup)
    say()
    say(f"DONE. Перезапустите Strata (или откройте Models) — в семействе {family} появится версия «{a.label}» с бейджем Custom.")
    return check(model_dir, merged, result_dir, shared, mtp, base_cfg_path, custom_pack, backup, custom_config)


if __name__ == "__main__":
    raise SystemExit(main())
