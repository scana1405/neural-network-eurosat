@echo off
setlocal
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" sunum\sunucu.py --tarayici
) else (
    python sunum\sunucu.py --tarayici
)
if errorlevel 1 (
    echo Sunum baslatilamadi. README.md dosyasindaki kurulum adimlarini kontrol edin.
    pause
)
