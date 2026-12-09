import argparse
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
LOCAL = "http://127.0.0.1:8765"
CHUNK = 4 * 1024 * 1024
MIME = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
        "/style.css": ("style.css", "text/css")}
LOCK = threading.RLock()


class Job:
    def __init__(self, base, size, language, speakers, owner, filename):
        self.id = secrets.token_hex(24)
        self.directory = base / self.id
        self.directory.mkdir(mode=0o700)
        self.size, self.language, self.speakers, self.owner = size, language, speakers, owner
        self.filename = filename
        self.offset = 0
        self.process = None
        (self.directory / "input").touch()

    def status(self):
        if self.process is None:
            return {"stage": "upload", "offset": self.offset}
        code = self.process.poll()
        if code is not None:
            for name in ("input", "pcm"):
                (self.directory / name).unlink(missing_ok=True)
            if code == 0:
                return {"stage": "done", "progress": 1}
            for name in ("audio.mp3", "result.json", "ffmpeg.log", "tracks.json", "tracks.tmp"):
                (self.directory / name).unlink(missing_ok=True)
        status = self.directory / "status.json"
        if status.exists():
            data = json.loads(status.read_text())
            if code is None or data["stage"] == "error":
                return data
        if code is not None:
            return {"stage": "error", "message": "Процесс завершился аварийно. Проверьте память и свободное место."}
        return {"stage": "probe"}

    def stop(self):
        if self.process and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
            except ProcessLookupError:
                self.process.wait()
        import shutil
        shutil.rmtree(self.directory, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def log_message(self, *_):
        pass

    def send_data(self, code, body=b"", content="application/json", headers=(), stream=None, size=None):
        self.send_response(code)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body) if size is None else size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Vary", "Origin, Access-Control-Request-Private-Network")
        if self.server.origin and self.headers.get("Origin") == self.server.origin:
            self.send_header("Access-Control-Allow-Origin", self.server.origin)
        for key, value in headers:
            self.send_header(key, str(value))
        self.end_headers()
        if self.command == "HEAD":
            return
        if stream is None:
            self.wfile.write(body)
            return
        while size:
            data = stream.read(min(size, 256 * 1024))
            if not data:
                break
            self.wfile.write(data)
            size -= len(data)

    def reply(self, data, code=200):
        self.send_data(code, json.dumps(data, ensure_ascii=False).encode())

    def length(self, maximum):
        length = int(self.headers.get("Content-Length", "0"))
        if self.headers.get("Transfer-Encoding") or not 0 <= length <= maximum:
            raise ValueError("Некорректный размер запроса.")
        return length

    def route(self):
        origin = self.headers.get("Origin")
        if (self.headers.get("Host") != "127.0.0.1:8765"
                or origin not in ({None, LOCAL, self.server.origin})
                or (origin is None and self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}
                    and self.path not in MIME)):
            return self.reply({"error": "Источник запроса запрещён."}, 403)
        if self.path in MIME and self.command in {"GET", "HEAD"}:
            filename, content = MIME[self.path]
            return self.send_data(200, (ROOT / "site" / filename).read_bytes(), content + "; charset=utf-8")

        if self.command == "OPTIONS" and self.path.startswith("/api/"):
            return self.send_data(204, headers=[
                ("Access-Control-Allow-Methods", "GET, HEAD, POST, PUT, DELETE"),
                ("Access-Control-Allow-Headers", "Content-Type, X-Transcriber-Key, X-Upload-Offset, Range"),
                ("Access-Control-Allow-Private-Network", "true"),
            ])
        match = re.fullmatch(r"/api/jobs/([a-f0-9]{48})(?:/(upload|start|result|audio))?", self.path)
        if match and match[2] == "audio" and self.command in {"GET", "HEAD"}:
            with LOCK:
                job = self.server.job
                if (not job or job.id != match[1] or job.owner != (origin or LOCAL)
                        or job.status()["stage"] != "done"):
                    return self.reply({"error": "Аудио недоступно."}, 404)
                source = (job.directory / "audio.mp3").open("rb")
            with source:
                return self.audio(source)

        expected = self.server.key if origin and origin != LOCAL else "local"
        key = self.headers.get("X-Transcriber-Key", "")
        if not hmac.compare_digest(key.encode(), expected.encode()):
            return self.reply({"error": "Неверный ключ подключения."}, 401)
        owner = origin or LOCAL
        if self.command == "GET" and self.path == "/api/health":
            models = self.server.models
            ready = (models / "whisper/config.json").is_file() and any(
                (models / "whisper" / name).is_file() for name in ("weights.npz", "weights.safetensors"))
            with LOCK:
                job = self.server.job
                current = ({"id": job.id, "filename": job.filename, **job.status()}
                           if job and job.owner == owner else None)
            return self.reply({"ready": ready, "current": current})
        with LOCK:
            return self.job_request(match, owner)

    def job_request(self, match, owner):
        job = self.server.job
        if self.path == "/api/jobs" and self.command == "POST":
            data = json.loads(self.rfile.read(self.length(4096)))
            size, language, speakers = data.get("size"), data.get("language"), data.get("speakers")
            filename = data.get("filename", "Расшифровка")
            if type(size) is not int or size <= 0 or language not in ("auto", "ru", "en") or type(speakers) is not bool:
                raise ValueError("Выберите непустой файл и язык.")
            if not isinstance(filename, str) or not filename or len(filename) > 1024:
                raise ValueError("Проверьте имя файла.")
            if job and (job.owner != owner or job.status()["stage"] not in {"done", "error"}):
                return self.reply({"error": "Сервис занят другой задачей. Дождитесь её завершения или отмените её в исходной вкладке."}, 409)
            new_job = Job(self.server.base, size, language, speakers, owner, filename)
            if job:
                job.stop()
            self.server.job = new_job
            return self.reply({"id": new_job.id}, 201)
        if not match or not job or match[1] != job.id or owner != job.owner:
            return self.reply({"error": "Запись недоступна."}, 404)
        operation = self.command, match[2]
        if operation == ("DELETE", None):
            job.stop()
            self.server.job = None
            return self.send_data(204)
        if operation == ("GET", None):
            return self.reply(job.status())
        if operation == ("PUT", "upload") and job.process is None:
            length = self.length(CHUNK)
            offset = int(self.headers.get("X-Upload-Offset", "-1"))
            if offset != job.offset or length <= 0 or offset + length > job.size:
                raise ValueError("Нарушена последовательность частей файла.")
            with (job.directory / "input").open("r+b") as output:
                output.seek(offset)
                remaining = length
                try:
                    while remaining:
                        data = self.rfile.read(min(remaining, 256 * 1024))
                        if not data:
                            raise ValueError("Передача записи прервалась.")
                        output.write(data)
                        remaining -= len(data)
                    output.flush()
                except BaseException:
                    output.truncate(offset)
                    raise
            job.offset += length
            return self.reply({"offset": job.offset})
        if operation == ("POST", "start") and job.process is None and job.offset == job.size:
            job.process = subprocess.Popen(
                [sys.executable, str(ROOT / "worker.py"), str(job.directory), str(self.server.models),
                 job.language, str(int(job.speakers))],
                start_new_session=True,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
            )
            return self.reply({"stage": "probe"}, 202)
        if operation == ("GET", "result") and job.status()["stage"] == "done":
            return self.send_data(200, (job.directory / "result.json").read_bytes())
        return self.reply({"error": "Операция недоступна на текущем этапе."}, 409)

    def audio(self, source):
        total = os.fstat(source.fileno()).st_size
        start, end = 0, total - 1
        status = 200
        headers = [("Accept-Ranges", "bytes")]
        if self.headers.get("Range"):
            match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", self.headers["Range"])
            if match and (match[1] or match[2]):
                if match[1]:
                    start = int(match[1])
                    if match[2]:
                        end = min(end, int(match[2]))
                else:
                    start = max(0, total - int(match[2]))
            if not match or not (match[1] or match[2]) or start > end:
                return self.send_data(416, headers=[("Content-Range", f"bytes */{total}")])
            status = 206
            headers.append(("Content-Range", f"bytes {start}-{end}/{total}"))
        source.seek(start)
        self.send_data(status, content="audio/mpeg", headers=headers, stream=source, size=end - start + 1)

    def handle_request(self):
        try:
            self.route()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except (ValueError, AttributeError) as error:
            self.reply({"error": str(error)}, 400)
        except OSError:
            self.reply({"error": "Ошибка диска или запуска обработки. Проверьте свободное место и зависимости."}, 500)

    do_GET = do_HEAD = do_POST = do_OPTIONS = do_DELETE = do_PUT = handle_request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages-origin")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--open", action="store_true", help="Открыть локальный интерфейс")
    args = parser.parse_args()
    if args.pages_origin and not re.fullmatch(r"https://[a-z0-9][a-z0-9-]*\.github\.io", args.pages_origin):
        parser.error("--pages-origin должен иметь вид https://username.github.io")
    with tempfile.TemporaryDirectory(prefix="gs-transcriber-") as directory:
        with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
            server.base, server.models, server.job = Path(directory), args.models.resolve(), None
            server.origin, server.key = args.pages_origin, secrets.token_urlsafe(24)
            print(f"Локальный интерфейс {LOCAL}/", flush=True)
            if server.origin:
                print(f"Разрешён {server.origin}\nКлюч подключения {server.key}", flush=True)
            if args.open:
                subprocess.run(["open", LOCAL + "/"], check=False)
            def stop(_signal, _frame):
                raise KeyboardInterrupt
            signal.signal(signal.SIGTERM, stop)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                with LOCK:
                    if server.job:
                        server.job.stop()


if __name__ == "__main__":
    main()
