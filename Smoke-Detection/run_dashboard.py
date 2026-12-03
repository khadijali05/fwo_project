"""Load Windows user settings and open the local monitoring dashboard."""
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
import winreg

ROOT = Path(__file__).resolve().parent
URL = "http://localhost:8501"

def load_settings():
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
        for name in ("SMOKE_DETECTION_ADMIN_USERNAME", "SMOKE_DETECTION_ADMIN_PASSWORD_HASH", "SMOKE_DETECTION_CAMERA_KEY"):
            try:
                os.environ[name] = winreg.QueryValueEx(key, name)[0]
            except FileNotFoundError:
                pass

def is_running():
    try:
        with urllib.request.urlopen(URL + "/_stcore/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False

def open_when_ready():
    for _ in range(90):
        if is_running():
            webbrowser.open(URL)
            return
        time.sleep(1)

def main():
    os.chdir(ROOT)
    load_settings()
    if is_running():
        webbrowser.open(URL)
        return 0
    if not all(os.environ.get(name) for name in ("SMOKE_DETECTION_ADMIN_USERNAME", "SMOKE_DETECTION_ADMIN_PASSWORD_HASH", "SMOKE_DETECTION_CAMERA_KEY")):
        result = subprocess.run([sys.executable, str(ROOT / "setup_security.py")])
        if result.returncode:
            return result.returncode
        load_settings()
    print("Starting Smoke Detection. Keep this window open. Press Ctrl+C to stop.")
    threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        return subprocess.call([sys.executable, "-m", "streamlit", "run", "dashboard.py", "--server.address=127.0.0.1", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"])
    except KeyboardInterrupt:
        return 0

if __name__ == "__main__":
    raise SystemExit(main())
