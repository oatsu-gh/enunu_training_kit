@REM prepare training data
.\PortableGit-2.52.0\bin\bash.exe .\run.sh --stage 0 --stop_stage 1
@if errorlevel 1 goto :error

PAUSE
@exit /b 0

:error
@echo === ERROR: the stage above failed. Please check the messages above. ===
PAUSE
@exit /b 1
