"""Start the API (port 8000) and the Streamlit UI (port 8501) together.   python scripts/run_all.py"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
env = {**os.environ, "PYTHONPATH": str(ROOT)}

api = subprocess.Popen([sys.executable, "-m", "uvicorn", "atlas.api.main:app", "--port", "8000"], cwd=ROOT, env=env)
time.sleep(2)
ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/app.py", "--server.port", "8501"], cwd=ROOT, env=env)
print("\nAPI docs : http://localhost:8000/docs\nApp      : http://localhost:8501\nCtrl+C to stop.\n")
try:
    ui.wait()
except KeyboardInterrupt:
    pass
finally:
    for proc in (ui, api):
        proc.terminate()
