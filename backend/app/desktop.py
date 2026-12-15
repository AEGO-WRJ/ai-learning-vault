import socket
from threading import Thread
import time
import httpx
import uvicorn
import webview
from .main import app, ROOT


def main():
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", 18765))
        except OSError:
            listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        listener.listen()
        server = uvicorn.Server(uvicorn.Config(app, access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 30
            with httpx.Client(trust_env=False) as client:
                while time.monotonic() < deadline and thread.is_alive():
                    try:
                        if client.get(url + "/api/health", timeout=18).is_success:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.15)
                else:
                    raise RuntimeError("本地服务启动失败")
            target = (
                url + "/"
                if (ROOT / "frontend/dist/index.html").exists()
                else url + "/docs"
            )
            webview.create_window(
                "个人学习知识库", target, width=1400, height=900, min_size=(1024, 700)
            )
            icon = ROOT / "assets/app-icon.ico"
            webview.start(icon=str(icon) if icon.is_file() else None)
        finally:
            server.should_exit = True
            thread.join(5)


if __name__ == "__main__":
    main()
