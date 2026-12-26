# Qwen4-35B-A3B UD-IQ4_XS + Russian-Fix LoRA для Strata 0.1.95

Здесь всё, чтобы вшить `qwen4-35b-a3b-ru-fix.gguf` (rank-1 LoRA, меняет только `output.weight`)
в `UD-IQ4_XS` так, чтобы модель работала в **десктопном приложении Strata** как Custom-версия,
а исходная модель и всё для перепаковки лежали в бэкапе.

## Текущая раскладка (после `package_ui.py`)

```
D:\StrataModels\models\qwen4-35b-a3b\               ← ИСХОДНАЯ модель (папка Strata setup, не менялась)
    Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf        сплит 1 (20,5 ГБ, 911 тензоров, 41 блок)
    Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf       PLE / n-gram шард (11,5 ГБ, 1 тензор)
    mmproj-BF16.gguf                                    зрение (0,9 ГБ)
    trunk40-UD-IQ4_XS.gguf + .prepared.json             40-слойная trunk-вью (19,9 ГБ)
    expert-profile-40x256.bin, mtp-rt\                  профиль экспертов, MTP-драфтер

D:\StrataModels\models\qwen4-35b-a3b-rufix\         ← ФИКШЕННАЯ модель (самодостаточная папка)
    trunk40-UD-IQ4_XS-rufix.gguf                        сшитый output.weight (19,9 ГБ) — единственный отличающийся файл
    Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf       hardlink на оригинал (0 байт)
    mmproj-BF16.gguf                                    hardlink на оригинал
    expert-profile-40x256.bin                           hardlink на оригинал
    mtp-rt\                                             hardlinks на 6 файлов оригинала
    README.txt

D:\StrataModels\packs\qwen4-35b-a3b-ud-iq4_xs\           официальный пак (не тронут, для исходной модели)
D:\StrataModels\packs\qwen4-35b-a3b-custom-russian-fix\ копия пака для фикшенной модели (0,8 ГБ)

D:\StrataModels\backup\qwen4-35b-a3b-original\       ← БЭКАП исходной модели для перепаковки
    сплит 1, PLE-шард, mmproj, trunk40-оригинал, профиль, mtp-rt   — hardlinks (0 байт сверху;
                                                                    данные выживают при удалении живых файлов)
    pack\                                               копия официального пака (0,8 ГБ)
    qwen4-35b-a3b-ru-fix.gguf                           копия LoRA
    README.txt                                          пошагово, как перепаковать заново

C:\Users\Eric\AppData\Local\Strata\install\
    strata-qwen4-35b-a3b-custom-russian-fix.json        конфиг Custom-сборки (custom=true, display_name="Russian-Fix",
                                                        base_family=qwen4-35b-a3b, base_model=UD-IQ4_XS,
                                                        custom_bytes=19922402432) — на него смотрит приложение
    run-qwen4-35b-a3b-custom-russian-fix.bat            запасной лаунчер (браузерный UI, порт 8080)
    strata-qwen4-35b-a3b-ud-iq4_xs.json / run-…bat      исходная модель (не тронуты)
```

Hardlinks работают только в пределах тома D: (все файлы на D:, так что ок).

## Как пользоваться в приложении

1. Открыть/перезапустить Strata Desktop → **Models → Qwen4-35B-A3B**: в списке версий появится
   **Russian-Fix** с бейджем **Custom** (рядом с обычной UD-IQ4_XS).
2. Выбрать её и нажать **Load** (или она уже загружена — проверено через API приложения:
   job `load` → `done`, summary «Russian-Fix is ready.», engine поднялся с `--pack …custom-russian-fix`
   и `--native …qwen4-35b-a3b-rufix\trunk40-UD-IQ4_XS-rufix.gguf`, подхватился Q6_K head.
3. Переключиться на исходную — выбрать в том же списке UD-IQ4_XS. Удаление исходной в приложении
   (а также пака/папки `qwen4-35b-a3b`) фикшенную не сломает: у неё свои hardlinks и своя копия пака.
4. Запасной запуск без приложения: `run-qwen4-35b-a3b-custom-russian-fix.bat` (server.py + браузер, порт 8080).

Почему Custom-версия видна в UI: приложение строит список версий из `catalog.families` + установленных
конфигов, у которых в JSON стоит `custom: true` (см. `custom_models.py` Strata). `package_ui.py` пишет ровно
эти поля (`custom`, `display_name`, `base_family`, `base_model`, `custom_bytes`, `model_name`), поэтому
модель попадает в семейство Qwen4-35B-A3B как обычная версия с бейджем Custom.
`custom_source` намеренно не указан: кнопка «Re-prepare» в приложении скажет, что исходных файлов нет —
это защита от случайной пересборки из оригинального (без LoRA) сплита.

## Как пользоваться GUI (`lora_gui.py`)

1. Запустить: двойной клик по `Запуск GUI.bat` (в корне проекта) — окно консоли у GUI не появляется
   (используется pythonw). Либо из терминала: `python src\lora_gui.py` (нужны Python 3.9+ и numpy).
2. Указать параметры:
   - **Папка с моделью** — папка Strata с оригинальной моделью (напр.
     `D:\StrataModels\models\nvidia-fp4-local-rufix` или `…\heretic-rufix`).
     Файл для слияния приложение определяет само: приоритет у trunk-вью (`trunk*.gguf` с меткой
     `.prepared.json`), затем сплит-1 (`*-00001-of-*.gguf`), затем прочие GGUF (`dense*.gguf`
     NVIDIA FP4-Local); кандидат проверяется на совместимость (отдельный `output.weight` типа
     Q6_K/Q8_0, архитектура `qwen4exp`, LoRA нацелена только на него). Определённый файл показан
     зелёной строкой под полями.
   - **LoRA (GGUF)** — файл адаптера.
   - **Папка для результата** — куда положить слитый файл; имя:auto- `<имя модели>-<суффикс>.gguf`.
   - **Суффикс результата** — часть имени результата после имени модели (по умолчанию `rufix`);
     если суффикс уже в конце имени модели, он не дублируется (`dense-rufix` + `rufix` → `dense-rufix.gguf`).
   - **Название сборки** — отображаемое имя Custom-версии в Strata (для шага 4).
3. **«1. Проверить»** — валидация совместимости (ничего не пишет).
4. **«2. Выполнить слияние»** — копия модели + патч только `output.weight`; прогресс-бар
   (% , скорость, ETA) и журнал. Кнопка «Отмена» прерывает процесс. Если целевой файл — часть
   сплита (`*-00001-of-*.gguf`), после слияния остальные части сплита автоматически переносятся
   в папку результата (hardlink, без доп. места на диске).
5. **«3. Проверить результат»** — побитовая сверка с оригиналом и проверка delta против B·A.
6. **«4. Упаковать в Strata»** — `package_ui.py` (Custom-сборка + бэкап, все пути берутся из полей
   GUI). Можно отметить галочку «После слияния сразу упаковать в Strata» — упаковка запустится
   автоматически после успешного слияния.

Важно про шаг 4: упаковка делает из слитой модели Custom-версию **уже установленной** в Strata
модели (берёт её официальный пак и run-конфиг). Если модель — просто скачанные GGUF-файлы, которые
не устанавливали в приложение, упаковка сообщит об этом: сначала установите модель в Strata
(Models → Use local model files), затем повторите. Слияние при этом работает с любой папкой модели.

## NVIDIA FP4-Local: прикрепление LoRA-адаптеров

Модель `D:\StrataModels\models\nvidia-fp4-local-rufix` устроена иначе, чем Heretic UD-IQ4_XS:
один плотный `dense-rufix.gguf` (3,39 ГБ, 901 тензор, `output.weight` — **Q8_0** [2048×248320],
архитектура `qwen4exp`), пак **внутри папки модели** (`pack\`, 17,6 ГБ: `experts.bin` + `dense.bin`),
PLE-шард `ple-nvfp4.gguf` (10,7 ГБ), `mmproj-BF16.gguf`, `expert-profile-40x256.bin`, `mtp-rt\`.
Движок Strata читает голову (`output.weight`) и проекции из `--native-dense-gguf` (этот GGUF),
а из пака — только экспеды и мелкие тензоры, поэтому слияние адаптера в dense-GGUF достаточно:
пересобирать пак не нужно.

Что поддерживает приложение:

1. **Слияние** — `merge_ru_fix.py` работает с `output.weight` типа Q8_0 наравне с Q6_K
   (де-квантование → W + scale·B·A → повторный Q8_0; размер файла и все смещения сохраняются).
   Погрешность повторного квантования Q8_0 — ~2,6% от дельты (у Q6_K было ~7,7%).
   Архитектура проверяется: модель и адаптер должны быть обе `qwen4exp`.
2. **Определение файла** — GUI находит `dense-rufix.gguf` в папке модели автоматически
   (`ple-nvfp4.gguf` и `mmproj*` отсеиваются проверкой совместимости).
3. **Упаковка в Strata** (`package_ui.py`) — для NVIDIA-раскладки:
   - шаблоном конфига служит уже установленный custom-конфиг этой же модели
     (`strata-qwen4-35b-a3b-custom-fp4-local.json`); новый конфиг пишется под новым тегом
     `qwen4-35b-a3b-custom-<имя сборки>`, оригинальный не трогается;
   - пак хадлинкуется в `D:\StrataModels\packs\<тег>\` (0 байт сверху — копия 17,6 ГБ не нужна);
   - в папку результата хадлинкуются `ple-nvfp4.gguf`, `mmproj-BF16.gguf`,
     `expert-profile-40x256.bin`, `mtp-rt\` (0 байт);
   - бэкап оригинала — `D:\StrataModels\backup\<имя папки модели>-original\` (хадлинки);
   - защита: если конфиг с таким тегом уже занят другой сборкой, упаковка отказывается
     (нужен другой `--label`).
4. **Проверено end-to-end** (26.12.2026): слияние RU-Fix в копию `dense-rufix.gguf` + верификация
   (байты вне `output.weight` идентичны, дельта = B·A с точностью 0,004093 против ожидаемых
   0,004092) и полная упаковка тестовой сборки — всё с кодом 0, тестовые артефакты удалены.

Ограничение: адаптер должен менять только `output.weight` (как RU-Fix). Адаптеры на другие
тензоры (например, abliteration) этим конвейером не сливаются.

## MTP-черновик (спекулятивное декодирование)

Для сборок семейства qwen4-35b-a3b приложение поддерживает MTP-ускорение декода (~1.5–2×):
папка `mtp-rt` (рантайм черновика, ~880 МиБ) + ключи ран-конфига `drafting: mtp`,
`qwen4_mtp: <путь>`, `qwen4_mtp_spec: 3`.

- Автоматически: в GUI — галочка «Собирать MTP-черновик при упаковке, если его нет (~1.7 ГБ)»
  (включена по умолчанию); `package_ui.py` без флага `--no-mtp-build` сам выполнит цепочку
  `mtp_fetch → mtp_pack → mtp_rt` в папку результата, поставит штампы и прописывает
  `qwen4_mtp`/`drafting` в конфиг сборки.
- Вручную: `tools/mtp_fetch.py fetch --out <папка> --family qwen4-35b-a3b`
  (1.72 ГБ, тензоры `mtp.*` оригинального чекпоинта Qwen/Qwen4-35B-A3B) →
  `tools/mtp_pack.py --src <папка> --experts q8_0 --out mtp-q8_0.gguf` →
  `tools/mtp_rt.py --gguf mtp-q8_0.gguf --out <папка>/mtp-rt`.
- `package_ui.py` ищет `mtp-rt` в папке оригинала, в папке результата и по пути из базового
  конфига; найденный — хадлинкует в папку результата и прописывает `qwen4_mtp`/`drafting`.
- Блок MTP (`blk.40`) у всех UD-квантов и её форков (напр. Heretic) идентичен оригиналу —
  один рантайм подходит нескольким сборкам.
- Проверка «нужен ли»: в логе движка (`<install>\strata-<tag>.log`) строки
  `drafts accepted N of M` — при ~80% принятых черновиков ускорение реальное.

## Файлы проекта

```
C:\Work\LoRA-Injector\
    Запуск GUI.bat        ← запуск двойным кликом (pythonw, без окна консоли у GUI)
    README.md
    src\
        lora_gui.py             tkinter-приложение: папка модели + LoRA + папка результата,
                                автоопределение файла слияния, слияние/проверка/упаковка
                                в фоне с прогрессом и журналом
        merge_ru_fix.py         merge LoRA в output.weight GGUF (inspect/merge/verify/name/self-test),
                                чистый numpy — вызывается GUI; «name» патчит general.name на месте
        package_ui.py           упаковка фикшенной модели в Custom-сборку приложения + бэкап
                                (hardlinks); автосборка trunk-вью (qwen4_split_gguf) и пака
                                (iq_pack, если официального пака нет); универсальная: пути из
                                аргументов/GUI — вызывается GUI
        qwen4-35b-a3b-ru-fix.gguf   LoRA Russian-Fix (501 216 байт), HF
                                0xHgageface/Qwen4-35B-A3B-Russian-Fix-LoRA
        test_synthetic.py       синтетический end-to-end тест merge на мини-GGUF
        test_prompts_ru.txt     10 русских промптов + чек-лист (CJK, английские вставки, склейки)
```

## Как перепаковать ещё раз

Вариант А — пересобрать всё из бэкапа/оригинала (например, если поменялась LoRA или trunk):

проще всего — через GUI (`Запуск GUI.bat`): указать модель/LoRA/результат → «Выполнить слияние» →
«Проверить результат» → «Упаковать в Strata». Либо из командной строки (из корня проекта):

```powershell
# 1) слить LoRA в копию trunk-вью (оригинал не меняется)
python src\merge_ru_fix.py merge --model "D:\StrataModels\backup\qwen4-35b-a3b-original\trunk40-UD-IQ4_XS.gguf" `
    --lora ".\src\qwen4-35b-a3b-ru-fix.gguf" --out "D:\StrataModels\models\qwen4-35b-a3b-rufix\trunk40-UD-IQ4_XS-rufix.gguf" --force
# 2) проверить результат
python src\merge_ru_fix.py verify --original "<тот же trunk>" --merged "<результат>" --lora ".\src\qwen4-35b-a3b-ru-fix.gguf"
# 3) перепаковать Custom-конфиг, копию пака, hardlinks и обновить бэкап
python src\package_ui.py
```

(Если merged-файл уже готов и менялись только конфиг/пак/бэкап — достаточно `python src\package_ui.py`.)

Вариант Б — пересобрать из скачанного Unsloth GGUF заново (как делала Strata):
`qwen4_split_gguf.py` из сплита 1 → `trunk40-UD-IQ4_XS.gguf`; `iq_pack.py --gguf <trunk> --out <pack> --compat-bf16`;
затем снова `lora_gui.py` (слияние + упаковка). Всё нужное для этого лежит в бэкапе (`pack\` уже готовая копия, если не менялся trunk).

Восстановить исходную модель в приложении, если её удалили: скопировать/связать файлы из бэкапа обратно
в `D:\StrataModels\models\qwen4-35b-a3b\` (и `pack\` в `…\packs\qwen4-35b-a3b-ud-iq4_xs\`) — подробности в
`D:\StrataModels\backup\qwen4-35b-a3b-original\README.txt`.

## Проверки merge (реальные веса)

- `output.weight` в trunk: Q6_K `[2048 × 248320]`, байты `[19 155 590 272, 19 572 767 872)`; merged-файл 19 922 402 432 байт,
  совпадает с trunk побитово везде, кроме этого диапазона (sha256 до `da729ef2…`, после `aa1d105e…`).
- SHA-256 merged-файла: `6AA8954533CE5183E3F831116EC1637EFC0694A851D9BA90513665EE204630EC`.
- actual delta RMS 0.004104 vs ожидаемая 0.004092; residual 0.000314 (7,67% от delta — шум повторного Q6_K);
  `cosine(actual delta, B·A) = 0.9969` (сверка через `gguf-py` Strata), наш dequant Q6_K = `gguf.quants.dequantize` бит-в-бит.
- На выборке 2048 строк: dequant 0,08 с, quant 1,8 с → весь merge 3 мин 48 с (копирование ~447 МБ/с).

## Интеграция с OpenCode (desktop / CLI 2.6.7)

OpenCode V2 читает глобальный `~/.config/opencode/opencode.jsonc` (бэкап до правки: `opencode.jsonc.bak-20261225-233216`).

- Провайдер `strata` (V2-секция `providers.strata`):
  `package: "@opencode/ai/providers/openai-compatible"`, `settings.baseURL: "http://127.0.0.1:<host-port>/v1"`, `settings.apiKey: "strata"`,
  `discovery: { "format": "openai" }` → OpenCode сам периодически читает `GET /v1/models` у локального API Strata Desktop
  (там перечислены **загруженные** инстансы: `qwen4-35b-a3b-custom-russian-fix`, при желании `qwen4-35b-a3b-ud-iq4_xs`).
  В `models` явно прописаны оба id с `capabilities: {tools: true, input: [text,image], output: [text]}` и `limit: {context: 204800, output: 16384}`.
- Старая V1-секция `provider.strata` тоже обновлена (её читает npm-CLI `opencode` 1.19.5: `opencode models strata`).
- Порт хоста Strata Desktop выбирается заново при каждом старте приложения (сейчас 47831), поэтому стоит watcher
  `~/.config/opencode/strata_port_sync.py` (запускается скрыто из `Startup\strata-opencode-sync.vbs`): находит живой
  port по `/api/health` + `/v1/models`, переписывает `baseURL` в `opencode.jsonc`; OpenCode перечитывает конфиг сам.
  Лог: `~/.config/opencode/strata_port_sync.log`. Проверка вручную: `python strata_port_sync.py --once` → печатает порт.
- В Strata включён auto-load (`POST /api/native/auto-load {"enabled":true}`), `lastLoaded` = `qwen4-35b-a3b-custom-russian-fix`:
  при следующем запуске приложения модель поднимется сама и сразу появится в `/v1/models`.
- Проверено: `GET /v1/models` отдаёт `qwen4-35b-a3b-custom-russian-fix` (`context_length 204800`, `input_modalities [text,image]`);
  `POST /v1/chat/completions` (stream, tools) → reasoning_content + `tool_calls` (`finish_reason: tool_calls`, вызов `get_weather("Москва")`);
  OpenCode CLI: `opencode-cli.exe models` показывает `strata/qwen4-35b-a3b-custom-russian-fix` и `strata/qwen4-35b-a3b-ud-iq4_xs`.
  Запуск из OpenCode: выбрать модель `strata/qwen4-35b-a3b-custom-russian-fix` в `/models` или
  `opencode-cli.exe run --model strata/qwen4-35b-a3b-custom-russian-fix "..."`. Системный промпт OpenCode (~9,8 тыс. токенов)
  Strata читает ~10 с (939 tok/s), генерация ~33–43 tok/s.

## Ограничения

- Скрипты поддерживают LoRA, меняющую только `output.weight`, в модели с `output.weight` типа
  Q6_K (Heretic UD-IQ4_XS) или Q8_0 (NVIDIA FP4-Local).
- Повторное квантование ослабляет LoRA по амплитуде: ~7,7% для Q6_K, ~2,6% для Q8_0 (свойство квантов).
- Для abliteration-LoRA (Heretic/SC117) нужен отдельный merge по десяткам тензоров — этот конвейер не подходит.
- После обновлений Strata приложение может перезаписать/пересоздать список Custom-сборок — тогда достаточно снова
  запустить `python package_ui.py` (он идемпотентен: hardlinks/папки не дублирует, конфиг перезаписывает).
