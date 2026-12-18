@echo off
setlocal
set "ROOT=%~dp0"
echo Starting AgroSense AI at http://127.0.0.1:8000 ...
"%ROOT%.venv\Scripts\python.exe" -m uvicorn smart_crop.api:app --app-dir "%ROOT%src" --host 127.0.0.1 --port 8000
pause
