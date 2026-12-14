"""Background jobs: one queue for GPU work (serial) and one for downloads."""

from __future__ import annotations

import itertools
import queue
import threading
import time
import traceback
from typing import Any, Callable


class Cancelled(Exception):
    """Raised inside a task when the job was cancelled."""


class TaskError(Exception):
    """An error with a message meant for the person using the editor."""

    def __init__(self, message: str, code: str = "error", **extra: Any):
        super().__init__(message)
        self.code = code
        self.extra = extra


class Job:
    def __init__(self, jid: str, task: str, req: dict, lane: str):
        self.id = jid
        self.task = task
        self.req = req
        self.lane = lane
        self.state = "queued"  # queued | running | done | error | cancelled
        self.fraction = 0.0
        self.message = "Waiting for the AI engine…"
        self.result: dict | None = None
        self.error: str | None = None
        self.code: str | None = None
        self.extra: dict = {}
        self.created = time.time()
        self.finished_at: float | None = None
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    # --- called by tasks -------------------------------------------------------------------
    def progress(self, fraction: float | None = None, message: str | None = None) -> None:
        with self._lock:
            if fraction is not None:
                self.fraction = max(0.0, min(1.0, float(fraction)))
            if message is not None:
                self.message = message
        self.check()

    def check(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    # --- called by the server --------------------------------------------------------------
    def cancel(self) -> None:
        self._cancel.set()
        with self._lock:
            if self.state == "queued":
                self.state = "cancelled"
                self.message = "Cancelled"
                self.finished_at = time.time()

    def to_json(self) -> dict:
        with self._lock:
            return {
                "id": self.id,
                "task": self.task,
                "state": self.state,
                "progress": round(self.fraction, 4),
                "message": self.message,
                "result": self.result,
                "error": self.error,
                "code": self.code,
                **({"details": self.extra} if self.extra else {}),
            }


class JobManager:
    def __init__(self, runners: dict[str, tuple[str, Callable[[Job, dict], dict]]]):
        self.runners = runners
        self.jobs: dict[str, Job] = {}
        self._ids = itertools.count(1)
        self._queues = {"gpu": queue.Queue(), "io": queue.Queue()}
        self._lock = threading.Lock()
        self.busy = threading.Event()
        self.last_activity = time.time()
        for lane, q in self._queues.items():
            threading.Thread(target=self._worker, args=(q,), name=f"fcai-{lane}", daemon=True).start()

    def submit(self, task: str, req: dict) -> Job:
        if task not in self.runners:
            raise TaskError(f"unknown task `{task}`", "bad_request")
        lane, _ = self.runners[task]
        with self._lock:
            jid = f"{int(time.time())}-{next(self._ids)}"
            job = Job(jid, task, req, lane)
            self.jobs[jid] = job
            # keep the table small: forget finished jobs older than an hour
            cutoff = time.time() - 3600
            for k in [k for k, j in self.jobs.items() if j.finished_at and j.finished_at < cutoff]:
                del self.jobs[k]
        self._queues[lane].put(job)
        self.last_activity = time.time()
        return job

    def get(self, jid: str) -> Job | None:
        with self._lock:
            return self.jobs.get(jid)

    def list(self) -> list[dict]:
        with self._lock:
            return [j.to_json() for j in self.jobs.values()]

    def _worker(self, q: "queue.Queue[Job]") -> None:
        while True:
            job = q.get()
            if job.state == "cancelled":
                continue
            _, run = self.runners[job.task]
            with job._lock:
                job.state = "running"
                job.message = "Starting…"
            self.busy.set()
            try:
                result = run(job, job.req)
                with job._lock:
                    job.result = result or {}
                    job.state = "done"
                    job.fraction = 1.0
                    job.message = (result or {}).get("message", "Done")
            except Cancelled:
                with job._lock:
                    job.state = "cancelled"
                    job.message = "Cancelled"
            except TaskError as e:
                with job._lock:
                    job.state = "error"
                    job.error = str(e)
                    job.code = e.code
                    job.extra = e.extra
                    job.message = str(e)
            except Exception as e:  # noqa: BLE001 - reported to the editor
                traceback.print_exc()
                with job._lock:
                    job.state = "error"
                    job.error = f"{type(e).__name__}: {e}"
                    job.code = "internal"
                    job.message = job.error
            finally:
                job.finished_at = time.time()
                self.last_activity = time.time()
                self.busy.clear()
