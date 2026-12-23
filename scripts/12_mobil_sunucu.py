"""Mobil uygulama icin API'yi ve ucretsiz Cloudflare tunelini birlikte baslatir.

Hesap gerekmez; tunel adresi her calistirmada degisir ve mobile/.env.local dosyasina
yazilir. Ctrl+C ile ikisi de kapanir.
Calistirma: uv run python scripts/12_mobil_sunucu.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from tez.paths import ROOT

PORT = 8000
LOCAL = f"http://127.0.0.1:{PORT}"
ENV_FILE = ROOT / "mobile" / ".env.local"
CLOUDFLARED = Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe")
API_WAIT_SEC = 180
TUNNEL_WAIT_SEC = 60
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def cloudflared() -> str:
    found = shutil.which("cloudflared") or (str(CLOUDFLARED) if CLOUDFLARED.exists() else None)
    if found is None:
        sys.exit("cloudflared bulunamadi: winget install --id Cloudflare.cloudflared -e")
    return found


def start_api() -> subprocess.Popen:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.api:api", "--host", "127.0.0.1",
         "--port", str(PORT), "--log-level", "warning"],
        cwd=ROOT, env=env,
    )
    deadline = time.time() + API_WAIT_SEC
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit("API baslatilamadi; yukaridaki hataya bak.")
        try:
            urllib.request.urlopen(f"{LOCAL}/health", timeout=2)
            return proc
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    proc.terminate()
    sys.exit("API zamaninda acilmadi.")


def start_tunnel() -> tuple[subprocess.Popen, str]:
    proc = subprocess.Popen(
        [cloudflared(), "tunnel", "--url", LOCAL, "--no-autoupdate"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    deadline = time.time() + TUNNEL_WAIT_SEC
    for line in proc.stderr:
        match = URL_RE.search(line)
        if match:
            # Gunluk okunmazsa boru dolar ve cloudflared durur.
            threading.Thread(target=proc.stderr.read, daemon=True).start()
            return proc, match.group(0)
        if time.time() > deadline:
            break
    proc.terminate()
    sys.exit("Tunel adresi alinamadi.")


def main() -> None:
    print("Modeller yukleniyor (yaklasik 1 dk)...", flush=True)
    api = start_api()
    tunnel = None
    try:
        tunnel, url = start_tunnel()
        ENV_FILE.write_text(f"EXPO_PUBLIC_API_URL={url}\n", encoding="utf-8")
        print(f"\nHazir. Sunucu adresi: {url}", flush=True)
        print("Uygulama icin baska bir terminalde: cd mobile; npx expo start", flush=True)
        print("Kapatmak icin Ctrl+C.", flush=True)
        api.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for proc in (tunnel, api):
            if proc is not None:
                proc.terminate()


if __name__ == "__main__":
    main()
