"""Repeated back-and-forth PTZ scan schedule."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Protocol

logger = logging.getLogger("camera.ptz_scan")


class PTZController(Protocol):
    def move_degrees(
        self,
        pan_deg: float = 0.0,
        tilt_deg: float = 0.0,
        speed: float = 0.5,
    ) -> dict[str, object]: ...


class PTZScanSchedule:
    """Home left, scan in alternating directions, and hold on targets."""

    def __init__(
        self,
        controller: PTZController,
        *,
        step_degrees: float = 45.0,
        sweep_degrees: float = 180.0,
        settle_seconds: float = 3.0,
        startup_delay_seconds: float = 5.0,
        target_recheck_seconds: float = 5.0,
        speed: float = 0.5,
        pan_degrees_per_second: float = 55.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if step_degrees <= 0 or sweep_degrees <= 0:
            raise ValueError("step_degrees and sweep_degrees must be greater than zero.")
        if settle_seconds < 0:
            raise ValueError("settle_seconds cannot be negative.")
        if startup_delay_seconds < 0:
            raise ValueError("startup_delay_seconds cannot be negative.")
        if target_recheck_seconds <= 0:
            raise ValueError("target_recheck_seconds must be greater than zero.")
        if not 0.1 <= speed <= 1.0:
            raise ValueError("speed must be between 0.1 and 1.0.")
        if pan_degrees_per_second <= 0:
            raise ValueError("pan_degrees_per_second must be greater than zero.")
        steps = sweep_degrees / step_degrees
        if not steps.is_integer():
            raise ValueError("sweep_degrees must be divisible by step_degrees.")

        self._controller = controller
        self._step_degrees = step_degrees
        self._maximum_step = int(steps)
        self._settle_seconds = settle_seconds
        self._startup_delay_seconds = startup_delay_seconds
        self._target_recheck_seconds = target_recheck_seconds
        self._speed = speed
        self._pan_degrees_per_second = pan_degrees_per_second
        self._clock = clock
        self._position_step = 0
        self._direction = 1
        self._started = False
        self._phase = "idle"
        self._next_due = clock()
        self._settle_until: float | None = None
        self._paused_until: float | None = None

    @property
    def position_degrees(self) -> float:
        """Current scan offset from the manually aligned starting endpoint."""
        return self._position_step * self._step_degrees

    def capture_due(self, now: float | None = None) -> bool:
        """Whether the current camera frame should be analyzed."""
        current_time = self._clock() if now is None else now
        if not self._started:
            return False
        if self._is_paused(current_time):
            return False
        if self._phase == "recheck":
            if current_time < self._next_due:
                return False
            self._phase = "capture"
        if self._phase == "settling":
            if self._settle_until is None or current_time < self._settle_until:
                return False
            self._phase = "capture"
            self._next_due = current_time
        return self._phase == "capture" and current_time >= self._next_due

    def capture_completed(
        self,
        *,
        target_detected: bool = False,
        now: float | None = None,
    ) -> None:
        """Schedule a recheck or the next scan movement after an analyzed still."""
        if self._phase != "capture":
            raise RuntimeError("No PTZ scan capture is currently due.")
        current_time = self._clock() if now is None else now
        if current_time < self._next_due:
            raise RuntimeError("PTZ scan capture completed before it was due.")
        if target_detected:
            self._phase = "recheck"
            self._next_due = current_time + self._target_recheck_seconds
            logger.info(
                "Target detected at %.0f degrees; holding position for a recheck.",
                self.position_degrees,
            )
        else:
            if self._position_step == self._maximum_step:
                self._direction = -1
            elif self._position_step == 0:
                self._direction = 1
            self._phase = "move"
            self._next_due = current_time

    def advance_if_due(self, now: float | None = None) -> bool:
        """Move one step when due; return whether a move was started."""
        current_time = self._clock() if now is None else now
        if not self._started:
            self.start(current_time)
            return True
        if self._is_paused(current_time):
            return False
        if self._phase != "move" or current_time < self._next_due:
            return False

        pan_degrees = self._step_degrees * self._direction
        self._start_move(pan_degrees, current_time)
        self._position_step += self._direction
        logger.info(
            "PTZ scan move %+.0f degrees to position %.0f degrees.",
            pan_degrees,
            self.position_degrees,
        )
        return True

    def pause_for(self, duration_seconds: float, now: float | None = None) -> None:
        """Pause captures and PTZ commands for a fixed duration."""
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be greater than zero.")
        if not self._started:
            raise RuntimeError("Start the PTZ scan before pausing it.")
        current_time = self._clock() if now is None else now
        pause_until = current_time + duration_seconds
        if self._paused_until is not None:
            pause_until = max(pause_until, self._paused_until)
        self._paused_until = pause_until

    def _is_paused(self, current_time: float) -> bool:
        if self._paused_until is None:
            return False
        if current_time < self._paused_until:
            return True
        self._paused_until = None
        return False

    def start(self, now: float | None = None) -> None:
        """Command the initial leftward sweep once, before detector startup."""
        if self._started:
            return
        current_time = self._clock() if now is None else now
        self._started = True
        self._position_step = 0
        self._direction = 1
        self._start_move(
            -self._step_degrees * self._maximum_step,
            current_time,
            wait_seconds=self._startup_delay_seconds,
        )
        logger.info(
            "PTZ scan sent initial leftward %.0f-degree move.",
            self._step_degrees * self._maximum_step,
        )

    def _start_move(
        self,
        pan_degrees: float,
        current_time: float,
        *,
        wait_seconds: float | None = None,
    ) -> None:
        result = self._controller.move_degrees(
            pan_deg=pan_degrees,
            tilt_deg=0,
            speed=self._speed,
        )
        movement_mode = result.get("mode", "unspecified")
        movement_seconds = (
            0.0
            if movement_mode == "timed_continuous_fallback"
            else abs(pan_degrees)
            / (self._pan_degrees_per_second * self._speed)
        )
        movement_completed_at = max(current_time, self._clock())
        if wait_seconds is None:
            movement_completed_at = max(
                current_time + movement_seconds,
                movement_completed_at,
            )
            wait_seconds = self._settle_seconds
        self._phase = "settling"
        self._settle_until = movement_completed_at + wait_seconds
        logger.info(
            "PTZ command pan=%+.0f degrees mode=%s; waiting %.1f seconds before capture.",
            pan_degrees,
            movement_mode,
            self._settle_until - current_time,
        )


__all__ = ["PTZScanSchedule"]
