# FWO Smoke Detection

FWO is a Python dashboard for detecting smoke from vehicles in CCTV streams and uploaded videos. It includes vehicle and license plate detection, camera monitoring, event storage, reports, and email alerts.

The application lives in [`Smoke-Detection/`](Smoke-Detection/). Its detailed setup guide is [`Smoke-Detection/README.md`](Smoke-Detection/README.md).

## Quick start

Use Windows 10 or 11, Python 3.10, and an NVIDIA GPU with a working driver. In PowerShell:

```powershell
cd Smoke-Detection
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup_security.py
streamlit run dashboard.py
```

The first model load downloads Florence-2 and EasyOCR files. The YOLO detector weights are included under `Smoke-Detection/models/`.

## Keep credentials private

Run `setup_security.py` to configure the administrator password and camera encryption key. Enter camera and email credentials in the dashboard; do not commit secrets or local data files.
