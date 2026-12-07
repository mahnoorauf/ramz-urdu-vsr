@echo off
rem Starts the Ramz demo with the REAL model (A, B and C). Edit ROOT if the folders move.
set ROOT=D:\GPU_Projects\ramz
set REPO=%ROOT%\ramz-urdu-vsr
call %ROOT%\ramz-env\Scripts\activate.bat
set RAMZ_PREDICTOR=model
set RAMZ_CODE_DIR=%ROOT%\code
set RAMZ_MODELS=%ROOT%\code\models
set RAMZ_AUTOAVSR=%ROOT%\auto_avsr
set RAMZ_CKPT=%ROOT%\checkpoints\vsr_trlrs2lrs3vox2avsp_base.pth
set RAMZ_REPO_ROOT=%REPO%
if not exist "%REPO%\data\metadata\phrases.csv" set RAMZ_PHRASES_CSV=%ROOT%\data\data_B\ramz_export_v1_6b20306\phrases.csv
cd /d %REPO%
python -m uvicorn --app-dir src/demo/backend server:app --port 8000
