@REM check path (tensorflow does not support japanese path)
@powershell -NoProfile -Command "$path='%CD%'; if($path -match '[^\x00-\x7F]'){exit 1}else{exit 0}" >nul 2>&1
@if %errorlevel% neq 0 (
    echo === WARNING!! ================================================================================
    echo  Current directory path has non-ASCII characters like Japanese Hiragana, Katakana, or Kanji.
    echo  This will result errors. Rename the directory or run this in a different directory.
    echo ==============================================================================================
    exit /b 1
)

@REM train nucleus timing model (optional; 01_PREPARE.bat is required in advance)
@REM set "use_nucleus_timing: true" in config.yaml to use it instead of timelag + duration models
.\PortableGit-2.52.0\bin\bash.exe .\run.sh --stage 5 --stop_stage 5
@if errorlevel 1 goto :error

PAUSE
@exit /b 0

:error
@echo === ERROR: the stage above failed. Please check the messages above. ===
PAUSE
@exit /b 1
