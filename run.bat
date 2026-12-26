@echo off
rem Windows: first run installs everything, later runs just start the site.
cd /d "%~dp0"
if not exist myenv py -3 -m venv myenv || (echo Install Python 3.12 or newer from python.org first. & pause & exit /b 1)
if not exist myenv\ready (
  myenv\Scripts\pip install -r requirements.txt || (pause & exit /b 1)
  echo ok> myenv\ready
)
myenv\Scripts\python app.py
pause
