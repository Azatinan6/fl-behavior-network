"""Terminal modu: kiosk simülasyonunu OpenCV penceresinde çalıştırır.

Kullanım (edge-node klasöründen):
    .venv\\Scripts\\python.exe src\\main.py

Web arayüzü için src/web_main.py (veya run_web.bat) kullanılır.
"""
from kiosk.session import KioskSession, load_config


def main():
    cfg = load_config("config.yaml")
    session = KioskSession(cfg)
    # OpenCV penceresi ana iş parçacığında açılmalı: SPACE = sonraki soru, Q = çıkış
    session.run(show_window=True)


if __name__ == "__main__":
    main()
