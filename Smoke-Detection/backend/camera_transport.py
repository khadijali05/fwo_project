"""Safe camera transports for RTSP streams and HTTP JPEG snapshots."""

from __future__ import annotations

import base64
import hashlib
import os
import re
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import unquote, urlsplit, urlunsplit

import cv2
import numpy as np


class CameraAuthError(RuntimeError):
    pass


def _digest_header(challenge: str, method: str, url: str, username: str, password: str) -> str:
    scheme, value = challenge.split(" ", 1)
    parts = urllib.request.parse_keqv_list(urllib.request.parse_http_list(value))
    algorithm = (parts.get("algorithm") or "MD5").upper()
    digest = hashlib.sha256 if algorithm.startswith("SHA-256") else hashlib.md5
    realm, nonce = parts.get("realm", ""), parts.get("nonce", "")
    uri = urlsplit(url).path or "/"
    if urlsplit(url).query:
        uri += "?" + urlsplit(url).query
    cnonce = os.urandom(8).hex()
    ha1 = digest(f"{username}:{realm}:{password}".encode()).hexdigest()
    if algorithm.endswith("-SESS"):
        ha1 = digest(f"{ha1}:{nonce}:{cnonce}".encode()).hexdigest()
    ha2 = digest(f"{method}:{uri}".encode()).hexdigest()
    qop = next((item.strip() for item in parts.get("qop", "").split(",") if item.strip() == "auth"), None)
    response = digest(
        f"{ha1}:{nonce}:00000001:{cnonce}:auth:{ha2}".encode()
        if qop else f"{ha1}:{nonce}:{ha2}".encode()
    ).hexdigest()
    fields = [f'username="{username}"', f'realm="{realm}"', f'nonce="{nonce}"', f'uri="{uri}"', f'response="{response}"']
    if qop:
        fields += ['qop=auth', 'nc=00000001', f'cnonce="{cnonce}"']
    if parts.get("opaque"):
        fields.append(f'opaque="{parts["opaque"]}"')
    return "Digest " + ", ".join(fields)


def http_snapshot(url: str, username: str | None, password: str | None, timeout: float = 10) -> np.ndarray:
    """Fetch and decode exactly one JPEG; never retries a rejected password."""
    def request(headers: dict[str, str] | None = None) -> bytes:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as response:
            return response.read()

    try:
        data = request()
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise
        challenges = error.headers.get_all("WWW-Authenticate") or []
        digest = next((item for item in challenges if item.lower().startswith("digest")), None)
        basic = next((item for item in challenges if item.lower().startswith("basic")), None)
        if digest:
            auth = _digest_header(digest, "GET", url, username or "", password or "")
        elif basic:
            token = base64.b64encode(f"{username or ''}:{password or ''}".encode()).decode()
            auth = "Basic " + token
        else:
            raise CameraAuthError("The camera requested unsupported authentication.") from None
        try:
            data = request({"Authorization": auth})
        except urllib.error.HTTPError as rejected:
            if rejected.code == 401:
                raise CameraAuthError("Camera authentication failed; no retry was attempted.") from None
            raise
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("The camera response was not a valid JPEG image.")
    return image


class SnapshotCapture:
    """VideoCapture-compatible polling adapter for HTTP snapshot cameras."""

    def __init__(self, url: str, username: str | None, password: str | None, interval: float = 0.2):
        parts = urlsplit(url)
        if parts.username is not None:
            username = unquote(parts.username)
            password = unquote(parts.password or "")
            host = parts.hostname or ""
            if parts.port:
                host += f":{parts.port}"
            url = urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))
        self.url, self.username, self.password = url, username, password
        self.interval = interval
        self._last = 0.0
        self._closed = False
        self._frame = None
        self._error = None

    def isOpened(self) -> bool:
        if self._closed:
            return False
        try:
            self._frame = http_snapshot(self.url, self.username, self.password)
            self._last = time.monotonic()
            self._error = None
            return True
        except Exception as exc:
            self._error = exc
            return False

    def read(self):
        if self._closed:
            return False, None
        delay = self.interval - (time.monotonic() - self._last)
        if delay > 0:
            time.sleep(delay)
        try:
            self._frame = http_snapshot(self.url, self.username, self.password)
            self._last = time.monotonic()
            return True, self._frame.copy()
        except Exception as exc:
            self._error = exc
            return False, None

    def release(self):
        self._closed = True
        self._frame = None

    def get(self, property_id: int) -> float:
        """Provide the small VideoCapture API used by the monitoring worker."""
        # Snapshot cameras do not expose a source FPS; the polling interval is
        # the effective frame rate for the application.
        if property_id == cv2.CAP_PROP_FPS:
            return 1.0 / self.interval if self.interval > 0 else 0.0
        return 0.0
