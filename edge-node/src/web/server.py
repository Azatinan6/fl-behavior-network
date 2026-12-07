"""Kiosk web arayüzünün FastAPI sunucusu.

* ``GET /``                    -> arayüz (static/index.html)
* ``GET /video_feed``          -> iskelet görüntüsünün MJPEG akışı (ham kare yok)
* ``WS  /ws``                  -> oturum durumu, saniyede ~5 kez
* ``GET /api/status``          -> oturum durumu (tek seferlik)
* ``POST /api/session/start``  -> oturumu başlat
* ``POST /api/session/next``   -> sonraki soruya geç
* ``POST /api/session/stop``   -> oturumu bitir
* ``POST /api/session/reset``  -> özet ekranından başlangıca dön
* ``GET /api/session/summary`` -> son oturumun özeti
"""
import asyncio
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from kiosk.session import KioskSession

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(session: KioskSession) -> FastAPI:
    app = FastAPI(title="FL Behavior Network Kiosk", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    async def status():
        return session.get_state()

    @app.post("/api/session/start")
    async def start():
        if not session.start():
            return JSONResponse({"ok": False, "message": "A session is already running."}, status_code=409)
        return {"ok": True}

    @app.post("/api/session/next")
    async def next_question():
        if not session.is_running():
            return JSONResponse({"ok": False, "message": "No session is running."}, status_code=409)
        session.request_next()
        return {"ok": True}

    @app.post("/api/session/stop")
    async def stop():
        session.request_stop()
        return {"ok": True}

    @app.post("/api/session/reset")
    async def reset():
        session.reset()
        return {"ok": True}

    @app.get("/api/session/summary")
    async def summary():
        data = session.get_summary()
        if data is None:
            return JSONResponse({"ok": False, "message": "No completed session yet."}, status_code=404)
        return data

    @app.get("/video_feed")
    async def video_feed():
        async def frames():
            last = None
            idle_ticks = 0
            while True:
                jpeg = session.get_jpeg()
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    idle_ticks = 0
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        + jpeg
                        + b"\r\n"
                    )
                elif not session.is_running():
                    idle_ticks += 1
                    if idle_ticks > 100:  # oturum yoksa ~4 sn sonra akışı kapat
                        break
                await asyncio.sleep(0.04)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                await websocket.send_json(session.get_state())
                await asyncio.sleep(0.2)
        except (WebSocketDisconnect, RuntimeError):
            pass

    return app
