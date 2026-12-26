@echo off
rem  LoRA Injector — запуск GUI двойным кликом.
rem  Запускает pythonw.exe с src\lora_gui.py (окна консоли у GUI не будет).
cd /d "%~dp0"
where pythonw.exe >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw.exe "src\lora_gui.py"
) else (
    rem  pythonw не найден в PATH — запасной вариант: обычный python (с консолью)
    start "" python.exe "src\lora_gui.py"
)
