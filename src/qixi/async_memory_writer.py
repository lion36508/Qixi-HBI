"""Bounded asynchronous SQLite writer for CPU-side QIXI experience persistence.

The worker owns its SQLite connection on its own thread. Policy-time reads stay
on the model thread; Sleep/checkpoint boundaries explicitly drain the queue so
the durable memory vault is never allowed to lag behind a published checkpoint.
"""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any


class AsyncSQLiteExperienceWriter:
    """Serialize verified facts and intervention evidence through a bounded queue."""

    def __init__(
        self,
        database: str | Path,
        *,
        max_queue: int = 256,
        ready_timeout: float = 30.0,
    ) -> None:
        if isinstance(max_queue, bool) or int(max_queue) < 1:
            raise ValueError("max_queue must be a positive integer")
        if float(ready_timeout) <= 0:
            raise ValueError("ready_timeout must be positive")
        self.database = str(database)
        if self.database == ":memory:":
            raise ValueError("asynchronous writer requires a file-backed SQLite database")
        Path(self.database).expanduser().resolve().parent.mkdir(
            parents=True, exist_ok=True
        )
        self._queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(
            maxsize=int(max_queue)
        )
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._failure: BaseException | None = None
        self._closed = False
        self._worker = threading.Thread(
            target=self._run,
            name="qixi-sqlite-experience-writer",
            daemon=True,
        )
        self._worker.start()
        if not self._ready.wait(timeout=float(ready_timeout)):
            self.close()
            raise TimeoutError("SQLite writer did not initialize before ready_timeout")
        self._raise_if_failed()

    def _set_failure(self, error: BaseException) -> None:
        with self._lock:
            if self._failure is None:
                self._failure = error

    def _raise_if_failed(self) -> None:
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise RuntimeError("asynchronous SQLite experience writer failed") from failure

    def _run(self) -> None:
        store = None
        try:
            from .permanent_memory import SQLiteSemanticMemory

            store = SQLiteSemanticMemory(self.database)
            self._ready.set()
            while True:
                item = self._queue.get()
                try:
                    if item is None:
                        return
                    if self._failure is not None:
                        continue
                    kind, payload = item
                    if kind == "fact":
                        store.put_fact(
                            payload["subject"],
                            payload["content"],
                            **payload["kwargs"],
                        )
                    elif kind == "intervention":
                        store.record_causal_intervention(**payload)
                    else:
                        raise ValueError(f"unsupported SQLite writer job {kind!r}")
                except BaseException as exc:
                    self._set_failure(exc)
                finally:
                    self._queue.task_done()
        except BaseException as exc:
            self._set_failure(exc)
            self._ready.set()
        finally:
            if store is not None:
                try:
                    store.close()
                except BaseException as exc:
                    self._set_failure(exc)
            self._ready.set()

    def _submit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("SQLite writer is closed")
        self._raise_if_failed()
        while True:
            self._raise_if_failed()
            if not self._worker.is_alive():
                self._raise_if_failed()
                raise RuntimeError("SQLite writer worker stopped unexpectedly")
            try:
                self._queue.put((kind, payload), timeout=0.1)
                return
            except queue.Full:
                continue

    def put_fact(
        self,
        subject: str,
        content: Any,
        *,
        confidence: float = 1.0,
        mx: float = 0.0,
        my: float | None = None,
        mz: float = 0.0,
    ) -> None:
        self._submit(
            "fact",
            {
                "subject": str(subject),
                "content": content,
                "kwargs": {
                    "confidence": float(confidence),
                    "mx": float(mx),
                    "my": None if my is None else float(my),
                    "mz": float(mz),
                },
            },
        )

    def record_causal_intervention(
        self, event_key: str, **payload: Any
    ) -> None:
        job = dict(payload)
        job["event_key"] = str(event_key)
        self._submit("intervention", job)

    def flush(self) -> None:
        """Wait until all queued writes are committed or surface the first error."""
        self._queue.join()
        self._raise_if_failed()

    def close(self) -> None:
        """Drain queued work, stop the worker and preserve any worker failure."""
        if self._closed:
            self._raise_if_failed()
            return
        self._closed = True
        if self._worker.is_alive():
            while True:
                try:
                    self._queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if not self._worker.is_alive():
                        break
        self._queue.join()
        if self._worker.is_alive():
            self._worker.join()
        self._raise_if_failed()

    def __enter__(self) -> "AsyncSQLiteExperienceWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
