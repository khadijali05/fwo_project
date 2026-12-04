"""Entry point: the dashboard plus the live video frame route.

Start with ``streamlit run app.py`` (``Run Dashboard.bat`` does this). The
dashboard itself is ``dashboard.py``; this file adds ``/live-stream/<camera_id>``
on the same port, which the Live monitoring page uses for smooth video.
``streamlit run dashboard.py`` still works, but live video then refreshes only
twice a second.
"""

import os

import streamlit as st

from backend import live_view

os.environ[live_view.ROUTES_ENV] = "1"

app = st.App("dashboard.py", routes=live_view.routes())
