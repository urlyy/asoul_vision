@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONPATH=%~dp0"
uv run --project "%~dp0." --locked python -m src %*
