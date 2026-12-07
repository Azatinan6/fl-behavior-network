"""Web modu: kiosk simülasyonunu tarayıcıdan yönetmek için yerel sunucuyu açar.

Kullanım (edge-node klasöründen):
    .venv\\Scripts\\python.exe src\\web_main.py
veya edge-node\\run_web.bat dosyasına çift tıklayın. Tarayıcı otomatik açılır:
    http://127.0.0.1:8000
"""
import argparse
import os
import threading
import webbrowser
from pathlib import Path

import uvicorn

# config.yaml ve model kayıt yolları edge-node klasörüne göre tanımlı
EDGE_NODE_DIR = Path(__file__).resolve().parent.parent
os.chdir(EDGE_NODE_DIR)

from kiosk.session import KioskSession, load_config  # noqa: E402
from web.server import create_app  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="FL Behavior Network kiosk web arayüzü")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    args = parser.parse_args()

    cfg = load_config("config.yaml")
    session = KioskSession(cfg)
    app = create_app(session)

    url = f"http://{args.host}:{args.port}"
    print(f"[INFO] Kiosk web arayüzü: {url}  (kapatmak için Ctrl+C)")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
