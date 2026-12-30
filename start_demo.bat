@echo off
cd /d "%~dp0"
if not exist "%~dp0.hf_cache\tmp" mkdir "%~dp0.hf_cache\tmp"

set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set HF_HOME=%~dp0.hf_cache
set HF_HUB_CACHE=%~dp0.hf_cache\hub
set HF_DATASETS_CACHE=%~dp0.hf_cache\datasets
set HF_HUB_DISABLE_XET=1
echo Starting Know When You Don't Know (EVSE Hybrid Assistant) on http://localhost:8501 ...
".\.venv\Scripts\streamlit.exe" run app.py --server.port 8501
pause
