@echo off
setlocal
echo ========================================================================
echo   Machine Learning Dojo — Local Research Workbench Launcher (Windows)
echo ========================================================================
cd /d "%~dp0"

if not exist "node_modules" (
  echo [setup] Installing frontend dependencies via npm install...
  call npm install
  if errorlevel 1 (
    echo [ERROR] npm install failed. Please ensure Node.js 20+ is installed.
    pause
    exit /b 1
  )
)

echo [launch] Opening http://localhost:5173 in your default browser shortly...
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:5173"
call npm run dev
endlocal
