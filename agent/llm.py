"""The one place that talks to the LLM: a Groq-hosted model through Groq's OpenAI-compatible API.

Set your key once, either as an environment variable or in a file named .env next to myseller.py:
    GROQ_API_KEY=gsk_...
    GROQ_MODEL=openai/gpt-oss-120b          (optional; this is the default)

    available()                          -> True if a key is set
    chat_json(system, messages, ...)     -> the model's JSON reply as a dict, or None

None means "no LLM answer" (no key, network error, rate limit, timeout or junk); every caller then
falls back to its rule or template, so the seller never depends on the LLM being reachable.
Standard library only. The HTTPS connection is kept open and reused, and a new connection that does not
open within 5 s is abandoned and tried once more (otherwise one lost packet costs Windows' 21 s connect timeout).
"""
import http.client
import json
import os
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit


def _load_env_file():
    path = Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


_load_env_file()
KEY = os.environ.get("GROQ_API_KEY", "").strip()
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()
URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/") + "/chat/completions"
CONNECT_TIMEOUT = 5

_url = urlsplit(URL)
_local = threading.local()                       # one kept-alive connection per thread


def available():
    return bool(KEY)


def chat_json(system, messages, temperature=0.3, max_tokens=200, timeout=30, seed=None, model=None):
    """One chat call in JSON mode. `messages` is a list of {"role", "content"} after the system prompt."""
    if not KEY:
        return None
    payload = {"model": model or MODEL, "temperature": temperature, "max_tokens": max_tokens,
               "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": system}] + list(messages)}
    if seed is not None:
        payload["seed"] = seed
    if "gpt-oss" in payload["model"]:              # reasoning model: think briefly, return only the answer
        payload.update(reasoning_effort="low", include_reasoning=False, max_tokens=max_tokens + 400)
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}",
               "User-Agent": "selling-to-machines-seller/1.0"}
    deadline = time.monotonic() + timeout
    for attempt in range(2):
        try:
            status, retry_after, data = _post(body, headers, deadline)
        except Exception:  # noqa: BLE001  network error or timeout -> caller falls back
            return None
        if status == 200:
            try:
                out = json.loads(json.loads(data)["choices"][0]["message"]["content"])
            except Exception:  # noqa: BLE001  junk -> caller falls back
                return None
            return out if isinstance(out, dict) else None
        wait = _seconds(retry_after)
        if status == 429 and attempt == 0 and wait is not None and wait <= 5 and time.monotonic() + wait < deadline - 1:
            time.sleep(wait)                         # rate limited: wait once if Groq says it is only a few seconds
            continue
        return None
    return None


def _post(body, headers, deadline):
    """POST on this thread's kept-alive connection -> (status, retry-after header, body bytes)."""
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining < 1:
            raise TimeoutError("no time left")
        try:
            conn = _connection()
            conn.sock.settimeout(remaining)
            conn.request("POST", _url.path, body, headers)
            r = conn.getresponse()
            data = r.read()
            if r.will_close:
                _drop()
            return r.status, r.getheader("retry-after"), data
        except (OSError, http.client.HTTPException):
            _drop()                                  # stale or stuck connection: open a fresh one, once
            if attempt:
                raise


def _connection():
    conn = getattr(_local, "conn", None)
    if conn is None:
        cls = http.client.HTTPSConnection if _url.scheme == "https" else http.client.HTTPConnection
        conn = cls(_url.hostname, _url.port, timeout=CONNECT_TIMEOUT)
        conn.connect()
        _local.conn = conn
    return conn


def _drop():
    conn = getattr(_local, "conn", None)
    if conn is not None:
        conn.close()
    _local.conn = None


def _seconds(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
