@echo off
REM Starts the API and the web app in two windows (Windows).
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat (call .venv\Scripts\activate.bat) else if exist venv\Scripts\activate.bat (call venv\Scripts\activate.bat)
start "DocuMind API" cmd /k python -m uvicorn api:app --port 8000
timeout /t 3 /nobreak > nul
start "DocuMind App" cmd /k python -m streamlit run app.py
