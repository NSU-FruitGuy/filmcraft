"""The engine's HTTP API on 127.0.0.1. Every request must carry the launch token."""

from __future__ import annotations

import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__, models
from .jobs import JobManager, TaskError


def _runners():
    # imported lazily so `serve` starts fast and a broken optional dependency only breaks its tool
    def extend(job, req):
        from .tasks import extend as t

        return t.run(job, req)

    def morph(job, req):
        from .tasks import morph as t

        return t.run(job, req)

    def reframe(job, req):
        from .tasks import reframe as t

        return t.run(job, req)

    def download(job, req):
        mid = req.get("model")
        if mid not in models.REGISTRY:
            raise TaskError(f"unknown model `{mid}`", "bad_request")
        models.download(mid, job)
        return {"model": mid, "message": f"{models.REGISTRY[mid]['title']} is ready"}

    return {
        "extend": ("gpu", extend),
        "morph": ("gpu", morph),
        "reframe": ("gpu", reframe),
        "download": ("io", download),
    }


class Engine:
    def __init__(self, token: str):
        self.token = token
        self.jobs = JobManager(_runners())
        self.stop = threading.Event()


def make_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"FilmCraftAI/{__version__}"

        def log_message(self, fmt, *args):  # quiet: the launcher keeps the log
            if os.environ.get("FCAI_DEBUG"):
                sys.stderr.write("fcai: " + fmt % args + "\n")

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _authorised(self) -> bool:
            given = self.headers.get("X-FCAI-Token", "")
            if hmac.compare_digest(given.encode(), engine.token.encode()):
                return True
            self._send(401, {"error": "missing or wrong token"})
            return False

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 64 * 1024 * 1024:
                raise TaskError("request too large", "bad_request")
            raw = self.rfile.read(n) if n else b"{}"
            v = json.loads(raw or b"{}")
            if not isinstance(v, dict):
                raise TaskError("expected a JSON object", "bad_request")
            return v

        def do_GET(self):  # noqa: N802
            if not self._authorised():
                return
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/api/ping":
                return self._send(200, {"ok": True, "version": __version__, "pid": os.getpid()})
            if path == "/api/status":
                return self._send(200, {"version": __version__, "gpu": models.gpu_info(), "models": models.status(), "busy": engine.jobs.busy.is_set()})
            if path == "/api/models":
                return self._send(200, {"models": models.status()})
            if path == "/api/jobs":
                return self._send(200, {"jobs": engine.jobs.list()})
            if path.startswith("/api/jobs/"):
                job = engine.jobs.get(path.rsplit("/", 1)[1])
                return self._send(200, job.to_json()) if job else self._send(404, {"error": "no such job"})
            self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if not self._authorised():
                return
            path = self.path.split("?", 1)[0].rstrip("/")
            try:
                body = self._body()
                if path == "/api/jobs":
                    task = body.get("task")
                    job = engine.jobs.submit(str(task), body)
                    return self._send(200, job.to_json())
                if path == "/api/models/download":
                    job = engine.jobs.submit("download", {"model": body.get("id")})
                    return self._send(200, job.to_json())
                if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    job = engine.jobs.get(path.split("/")[3])
                    if not job:
                        return self._send(404, {"error": "no such job"})
                    job.cancel()
                    return self._send(200, job.to_json())
                if path == "/api/unload":
                    models.CACHE.clear()
                    return self._send(200, {"ok": True})
                if path == "/api/shutdown":
                    engine.stop.set()
                    return self._send(200, {"ok": True})
            except TaskError as e:
                return self._send(400, {"error": str(e), "code": e.code})
            except json.JSONDecodeError as e:
                return self._send(400, {"error": f"bad JSON: {e}", "code": "bad_request"})
            self._send(404, {"error": "not found"})

    return Handler


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    if os.name == "nt":
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def serve(port: int, token: str, parent_pid: int = 0, ready_file: str | None = None) -> None:
    engine = Engine(token)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine))
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True, name="fcai-http").start()
    if ready_file:
        with open(ready_file + ".part", "w") as f:
            json.dump({"port": port, "pid": os.getpid()}, f)
        os.replace(ready_file + ".part", ready_file)
    print(f"FilmCraft AI engine {__version__} listening on 127.0.0.1:{port}", flush=True)
    while not engine.stop.wait(2.0):
        if parent_pid and not _pid_alive(parent_pid):
            break  # the launcher is gone: nothing can reach us any more
    httpd.shutdown()
