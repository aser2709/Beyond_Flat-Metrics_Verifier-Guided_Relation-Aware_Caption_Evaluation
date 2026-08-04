"""Dependency-free RTPT compatibility implementation.

This module supports the interface used by the locked preprocessing
generators while avoiding a pip/network dependency inside Docker images.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional


def _format_seconds(seconds: Optional[float]) -> str:
    if seconds is None:
        return "unknown"

    seconds = max(0.0, float(seconds))

    if seconds < 60:
        return f"{seconds:.2f}s"

    minutes, seconds = divmod(int(round(seconds)), 60)

    if minutes < 60:
        return f"{minutes:02d}m:{seconds:02d}s"

    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}h:{minutes:02d}m:{seconds:02d}s"


class RTPT:
    """Small drop-in replacement for ``rtpt.rtpt.RTPT``.

    Supported common interface:

    - RTPT(name_initials=..., experiment_name=..., max_iterations=...)
    - start()
    - step(subtitle=...)
    - update(subtitle=...)
    - set_max_iterations(...)
    """

    def __init__(
        self,
        name_initials: str = "",
        experiment_name: str = "process",
        max_iterations: int = 1,
        iteration_start: int = 0,
        moving_average_window_size: int = 100,
        automatic_updates: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        del args
        del kwargs

        self.name_initials = str(name_initials)
        self.experiment_name = str(experiment_name or "process")
        self.max_iterations = max(0, int(max_iterations))
        self.current_iteration = max(0, int(iteration_start))
        self.iteration_start = self.current_iteration

        self.moving_average_window_size = max(
            1,
            int(moving_average_window_size),
        )
        self.automatic_updates = bool(automatic_updates)

        self.started = False
        self.start_time: Optional[float] = None
        self.last_step_time: Optional[float] = None
        self.subtitle = ""

        # The fallback logs each step by default. It can be reduced for very
        # large runs by setting RTPT_PRINT_EVERY to an integer greater than 1.
        self.print_every = max(
            1,
            int(os.environ.get("RTPT_PRINT_EVERY", "1")),
        )

    def start(self) -> "RTPT":
        now = time.perf_counter()

        self.started = True
        self.start_time = now
        self.last_step_time = now

        self._print_progress(force=True)
        return self

    def set_max_iterations(self, max_iterations: int) -> None:
        self.max_iterations = max(0, int(max_iterations))

    def step(
        self,
        subtitle: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        del args
        del kwargs

        if not self.started:
            self.start()

        if subtitle is not None:
            self.subtitle = str(subtitle)

        self.current_iteration += 1
        self.last_step_time = time.perf_counter()

        force = (
            self.current_iteration >= self.max_iterations
            if self.max_iterations > 0
            else True
        )

        if (
            force
            or self.current_iteration == 1
            or self.current_iteration % self.print_every == 0
        ):
            self._print_progress(force=force)

    def update(
        self,
        subtitle: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self.step(
            subtitle=subtitle,
            *args,
            **kwargs,
        )

    def get_elapsed_time(self) -> float:
        if self.start_time is None:
            return 0.0

        return max(
            0.0,
            time.perf_counter() - self.start_time,
        )

    def get_remaining_time(self) -> Optional[float]:
        completed = (
            self.current_iteration
            - self.iteration_start
        )

        total = (
            self.max_iterations
            - self.iteration_start
        )

        if completed <= 0 or total <= 0:
            return None

        elapsed = self.get_elapsed_time()
        remaining_iterations = max(
            0,
            total - completed,
        )

        return (
            elapsed
            / completed
            * remaining_iterations
        )

    def _print_progress(self, force: bool = False) -> None:
        del force

        elapsed = self.get_elapsed_time()
        remaining = self.get_remaining_time()

        maximum = self.max_iterations

        if maximum > 0:
            progress_text = (
                f"{self.current_iteration}/{maximum}"
            )
        else:
            progress_text = str(self.current_iteration)

        subtitle_text = (
            f" item={self.subtitle}"
            if self.subtitle
            else ""
        )

        print(
            f"[RTPT] {self.experiment_name} "
            f"{progress_text} "
            f"elapsed={_format_seconds(elapsed)} "
            f"remaining={_format_seconds(remaining)}"
            f"{subtitle_text}",
            flush=True,
        )

    def __enter__(self) -> "RTPT":
        return self.start()

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> bool:
        del exc_type
        del exc_value
        del traceback
        return False
