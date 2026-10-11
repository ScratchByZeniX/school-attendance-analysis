@echo off
cd /d "%~dp0"
echo ========================================================
echo Starting Attendance & Performance Analysis Dashboard
echo ========================================================
echo.
.\.venv\Scripts\streamlit.exe run app.py
pause
