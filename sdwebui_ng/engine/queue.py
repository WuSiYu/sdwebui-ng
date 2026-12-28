"""Server-side Persistent Generation Queue for WebUI Studio.
Allows non-preemptive task queueing while GPU is busy, per-item cancellation,
and seamless live progress + output recovery across browser refreshes and mobile disconnects.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Callable

from sdwebui_ng.engine.pipeline import Img2ImgParams, SDXLPipelineManager, Txt2ImgParams


@dataclass
class StudioQueueTask:
    task_id: int
    mode: str  # "txt2img" | "img2img"
    params: Txt2ImgParams | Img2ImgParams
    summary: str
    batch_count: int
    width: int
    height: int
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    status: str = "queued"  # "queued" | "running" | "completed" | "cancelled" | "failed"
    items: list[dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0
    done_steps: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "mode": self.mode,
            "summary": self.summary,
            "batch_count": self.batch_count,
            "width": self.width,
            "height": self.height,
            "status": self.status,
            "created_at": round(self.created_at, 3),
        }

    def to_completed_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "mode": self.mode,
            "summary": self.summary,
            "batch_count": self.batch_count,
            "width": self.width,
            "height": self.height,
            "status": self.status,
            "items": self.items,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "done_steps": self.done_steps,
            "timings_ms": self.timings_ms,
            "error": self.error,
            "finished_at": round(self.finished_at or time.time(), 3),
        }


class StudioQueueManager:
    def __init__(
        self,
        get_pipe: Callable[[], SDXLPipelineManager],
        format_result_items: Callable[[Any, int], list[dict[str, Any]]],
    ) -> None:
        self._get_pipe = get_pipe
        self._format_items = format_result_items
        self._cond = threading.Condition()
        self._next_id = 1
        self._pending: deque[StudioQueueTask] = deque()
        self._active: StudioQueueTask | None = None
        self._completed: deque[StudioQueueTask] = deque(maxlen=16)
        self._latest_by_mode: dict[str, StudioQueueTask] = {}
        self._last_finished_id = 0
        self._worker_started = False

    def _ensure_worker(self) -> None:
        if self._worker_started:
            return
        self._worker_started = True
        t = threading.Thread(target=self._worker_loop, name="sdwebui-studio-queue", daemon=True)
        t.start()

    def enqueue(
        self,
        mode: str,
        params: Txt2ImgParams | Img2ImgParams,
        summary: str,
    ) -> dict[str, Any]:
        with self._cond:
            self._ensure_worker()
            tid = self._next_id
            self._next_id += 1
            task = StudioQueueTask(
                task_id=tid,
                mode=mode,
                params=params,
                summary=summary,
                batch_count=max(1, int(params.batch_count)),
                width=int(params.width),
                height=int(params.height),
            )
            self._pending.append(task)
            self._cond.notify_all()
            return {
                "task_id": tid,
                "position": len(self._pending),
                "queue": self._snapshot_unlocked(after_task=self._last_finished_id),
            }

    def cancel(self, task_id: int | None = None, clear_all: bool = False) -> dict[str, Any]:
        removed = 0
        with self._cond:
            if clear_all:
                removed = len(self._pending)
                for t in self._pending:
                    t.status = "cancelled"
                self._pending.clear()
            elif task_id is not None:
                kept: deque[StudioQueueTask] = deque()
                for t in self._pending:
                    if t.task_id == task_id:
                        t.status = "cancelled"
                        removed += 1
                    else:
                        kept.append(t)
                self._pending = kept
            snap = self._snapshot_unlocked(after_task=self._last_finished_id)
        return {"removed": removed, "queue": snap}

    def snapshot(self, after_task: int | None = None, include_latest_by_mode: bool = False) -> dict[str, Any]:
        with self._cond:
            return self._snapshot_unlocked(
                after_task=after_task,
                include_latest_by_mode=include_latest_by_mode,
            )

    def _snapshot_unlocked(
        self,
        after_task: int | None = None,
        include_latest_by_mode: bool = False,
    ) -> dict[str, Any]:
        finished: list[dict[str, Any]] = []
        if after_task is not None:
            for t in self._completed:
                if t.task_id > after_task:
                    finished.append(t.to_completed_dict())
        out: dict[str, Any] = {
            "active_task": self._active.to_summary_dict() if self._active is not None else None,
            "queued_tasks": [t.to_summary_dict() for t in self._pending],
            "queued_count": len(self._pending),
            "last_finished_task_id": self._last_finished_id,
            "finished_tasks": finished,
        }
        if include_latest_by_mode:
            out["latest_completed"] = {
                m: t.to_completed_dict() for m, t in self._latest_by_mode.items() if t.items
            }
        return out

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending:
                    self._cond.wait()
                task = self._pending.popleft()
                task.status = "running"
                task.started_at = time.time()
                self._active = task

            pm = self._get_pipe()
            try:
                if task.mode == "txt2img":
                    assert isinstance(task.params, Txt2ImgParams)
                    res = pm.txt2img(task.params)
                    fallback_seed = task.params.seed
                    req_steps = task.params.steps
                else:
                    assert isinstance(task.params, Img2ImgParams)
                    res = pm.img2img(task.params)
                    fallback_seed = task.params.seed
                    req_steps = task.params.steps

                items = self._format_items(res, fallback_seed)
                done_steps = pm.state.sampling_step or pm.state.sampling_steps or (
                    int(req_steps) * max(1, len(items))
                )
                task.items = items
                task.elapsed_sec = res.elapsed_sec
                task.done_steps = done_steps
                task.timings_ms = {k: round(v, 1) for k, v in res.timings_ms.items()}
                task.status = "completed"
                # Release heavy PIL references on Img2ImgParams once finished so queue history takes ~0 RAM
                if isinstance(task.params, Img2ImgParams):
                    task.params.init_image = None
                    task.params.mask_image = None
                    task.params.sketch_image = None
            except Exception as exc:
                task.status = "failed"
                task.error = str(exc)
            finally:
                task.finished_at = time.time()
                with self._cond:
                    self._completed.append(task)
                    if task.status == "completed" and task.items:
                        self._latest_by_mode[task.mode] = task
                    self._last_finished_id = task.task_id
                    self._active = None
