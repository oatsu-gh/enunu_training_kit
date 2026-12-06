@REM pack trained models
@REM before packing, you need to edit "vocoder_eval_checkpoint" in config.yaml .
.\PortableGit-2.52.0\bin\bash.exe .\run.sh --stage 99 --stop_stage 99
@if errorlevel 1 goto :error

PAUSE
@exit /b 0

:error
@echo === ERROR: the stage above failed. Please check the messages above. ===
PAUSE
@exit /b 1
