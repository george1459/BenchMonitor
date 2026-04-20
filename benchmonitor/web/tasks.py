"""Async tasks for executing benchmarks and streaming updates."""
from __future__ import annotations

import asyncio
from datetime import datetime
import logging
from typing import Callable, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from ..tracker import BenchmarkTracker
from ..config import TrackerConfig
from ..openai_responses import OpenAIResponsesClient
from ..reporting import NullReporter
from . import models
from .reporter import StreamingReporter
from ..db import get_session

logger = logging.getLogger(__name__)


class RunManager:
    """Coordinates background benchmark runs and event streaming."""

    def __init__(self) -> None:
        self._queues: Dict[UUID, asyncio.Queue] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._startup_retries = 3
        self._startup_retry_delay = 3.0

    def _get_queue(self, run_id: UUID) -> asyncio.Queue:
        return self._queues.setdefault(run_id, asyncio.Queue())

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._loop is None or self._loop is not loop:
            self._loop = loop

    def publish(self, run_id: UUID, event: dict) -> None:
        queue = self._get_queue(run_id)
        loop = self._loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = asyncio.get_event_loop_policy().get_event_loop()
            self.set_loop(loop)
        if loop.is_running():
            loop.call_soon_threadsafe(queue.put_nowait, event)
        else:
            queue.put_nowait(event)
        logger.info("run %s event %s", run_id, event.get("type"))
        print(f"[RunManager] run {run_id} event {event}")

    async def stream(self, run_id: UUID):
        queue = self._get_queue(run_id)
        try:
            while True:
                event = await queue.get()
                yield event
                if event.get("type") in {"complete", "error"}:
                    break
        finally:
            await asyncio.sleep(0)
            self._queues.pop(run_id, None)

    def launch(
        self,
        run_id: UUID,
        benchmark: str,
        use_responses: bool,
        model: str | None,
        original_paper: Optional[dict],
        skip_abstract: bool,
    ) -> None:
        """Start a background benchmark run."""
        loop = self._loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = asyncio.get_event_loop_policy().get_event_loop()
            self.set_loop(loop)
        loop.create_task(
            self._execute_run(run_id, benchmark, use_responses, model, original_paper, skip_abstract)
        )

    async def _execute_run(
        self,
        run_id: UUID,
        benchmark: str,
        use_responses: bool,
        model: str | None,
        original_paper: Optional[dict],
        skip_abstract: bool,
    ) -> None:
        def _run_sync():
            with get_session(write=True) as session:
                run = session.get(models.Run, run_id)
                if not run:
                    return
                run.status = "running"
                run.started_at = datetime.utcnow()
            self.publish(run_id, {"type": "status", "message": "Initializing tracker"})
            try:
                self._perform_run(run_id, benchmark, use_responses, model, original_paper, skip_abstract)
            except Exception as exc:  # noqa: BLE001
                with get_session(write=True) as session:
                    reporter = StreamingReporter(
                        run_id=run_id,
                        db=session,
                        publish_event=lambda event: self.publish(run_id, event),
                    )
                    reporter.log_failure(exc)
                return

        attempt = 1
        while True:
            try:
                await asyncio.to_thread(_run_sync)
                return
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Run %s failed to start on attempt %s/%s",
                    run_id,
                    attempt,
                    self._startup_retries,
                )
                if attempt >= self._startup_retries:
                    await self._report_startup_failure(run_id, exc)
                    return
                delay = self._startup_retry_delay
                self.publish(
                    run_id,
                    {
                        "type": "status",
                        "message": f"Run initialization failed (attempt {attempt}/{self._startup_retries}); retrying in {delay:.0f}s",
                    },
                )
                await asyncio.sleep(delay)
                attempt += 1

    def _perform_run(
        self,
        run_id: UUID,
        benchmark: str,
        use_responses: bool,
        model: str | None,
        original_paper: Optional[dict],
        skip_abstract: bool,
    ) -> None:
        if not use_responses:
            raise ValueError("Web runs currently require use_responses=True")

        with get_session(write=True) as session:
            run = session.get(models.Run, run_id)
            if not run:
                return
            run.status = "running"
            run.started_at = datetime.utcnow()

            config = TrackerConfig.from_env()
            config.use_openai_responses = use_responses
            config.skip_abstract_screening = bool(skip_abstract)
            if model:
                config.llm_model = model

            responses_client = OpenAIResponsesClient(
                model=config.llm_model or "gpt-4o-mini"
            )
            tracker = BenchmarkTracker(
                responses_client=responses_client,
                config=config,
                reporter=StreamingReporter(
                    run_id=run_id,
                    db=session,
                    publish_event=lambda event: self.publish(run_id, event),
                ),
            )

            logger.info("Starting tracker for run %s benchmark %s", run_id, benchmark)
            print(f"[RunManager] starting tracker run={run_id} benchmark={benchmark}")
            tracker.analyze_benchmark(benchmark, original_paper=original_paper)

    async def _report_startup_failure(self, run_id: UUID, error: Exception) -> None:
        self.publish(
            run_id,
            {
                "type": "status",
                "message": "Run initialization failed; aborting.",
            },
        )

        def _log_failure():
            with get_session(write=True) as session:
                reporter = StreamingReporter(
                    run_id=run_id,
                    db=session,
                    publish_event=lambda event: self.publish(run_id, event),
                )
                reporter.log_failure(error)

        try:
            await asyncio.to_thread(_log_failure)
        except Exception:  # noqa: BLE001
            logger.exception("Unable to record startup failure for run %s", run_id)


run_manager = RunManager()
