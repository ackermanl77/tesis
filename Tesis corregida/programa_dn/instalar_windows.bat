@echo off
REM Crea un entorno virtual e instala las dependencias del programa.
REM Uso: doble clic, o desde "Anaconda Prompt": instalar_windows.bat
cd /d "%~dp0"
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -e ".[pruebas,notebook]"
echo.
echo Probando la instalacion...
python -m pytest -q
python estres.py 2000 1 20
pause
