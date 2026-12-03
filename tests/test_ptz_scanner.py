from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import config
from camera import PTZScanSchedule
from detection.animal_detector import Detection
from main import run_preview


class FakePTZController:
    def __init__(self) -> None:
        self.moves: list[float] = []

    def move_degrees(
        self,
        pan_deg: float = 0.0,
        tilt_deg: float = 0.0,
        speed: float = 0.5,
    ) -> dict[str, object]:
        del tilt_deg, speed
        self.moves.append(pan_deg)
        return {"action": "move_degrees"}


def test_scan_schedule_homes_left_then_sweeps_back_and_forth() -> None:
    controller = FakePTZController()
    schedule = PTZScanSchedule(
        controller,
        step_degrees=45,
        sweep_degrees=180,
        settle_seconds=3,
        startup_delay_seconds=5,
        clock=lambda: 0.0,
    )

    assert schedule.position_degrees == 0
    assert not schedule.capture_due(0)
    assert schedule.advance_if_due(0)
    assert controller.moves == [-180]
    assert not schedule.capture_due(4.9)
    assert schedule.capture_due(5)

    now = 5.0
    for expected_position in (45, 90, 135, 180):
        schedule.capture_completed(now=now)
        assert schedule.advance_if_due(now)
        assert controller.moves[-1] == 45
        assert schedule.position_degrees == expected_position
        assert not schedule.capture_due(now + 4.6)
        now += 4.7
        assert schedule.capture_due(now)

    for expected_position, expected_move in (
        (135, -45),
        (90, -45),
        (45, -45),
        (0, -45),
        (45, 45),
    ):
        schedule.capture_completed(now=now)
        assert schedule.advance_if_due(now)
        assert controller.moves[-1] == expected_move
        assert schedule.position_degrees == expected_position
        assert not schedule.capture_due(now + 4.6)
        now += 4.7
        assert schedule.capture_due(now)

    assert controller.moves == [-180, 45, 45, 45, 45, -45, -45, -45, -45, 45]


def test_target_detection_holds_position_until_clear() -> None:
    controller = FakePTZController()
    schedule = PTZScanSchedule(controller, clock=lambda: 0.0)

    assert schedule.advance_if_due(0)
    assert schedule.capture_due(5)
    schedule.capture_completed(target_detected=True, now=5)
    assert not schedule.capture_due(9.9)
    assert schedule.capture_due(10)
    assert not schedule.advance_if_due(10)

    schedule.capture_completed(target_detected=False, now=10)
    assert schedule.advance_if_due(10)
    assert controller.moves == [-180, 45]


def test_pause_holds_camera_and_resumes_at_same_scan_position() -> None:
    controller = FakePTZController()
    schedule = PTZScanSchedule(controller, clock=lambda: 0.0)

    assert schedule.advance_if_due(0)
    assert schedule.capture_due(5)
    schedule.capture_completed(target_detected=True, now=5)
    schedule.pause_for(300, now=5)

    assert not schedule.capture_due(304.9)
    assert not schedule.advance_if_due(304.9)
    assert schedule.capture_due(305)
    schedule.capture_completed(now=305)
    assert schedule.advance_if_due(305)
    assert controller.moves == [-180, 45]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"step_degrees": 0}, "step_degrees"),
        ({"sweep_degrees": 100}, "divisible"),
        ({"settle_seconds": -1}, "settle_seconds"),
        ({"startup_delay_seconds": -1}, "startup_delay_seconds"),
        ({"target_recheck_seconds": 0}, "target_recheck_seconds"),
    ],
)
def test_scan_schedule_rejects_invalid_timing_and_steps(
    options: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        PTZScanSchedule(FakePTZController(), **options)


def test_preview_only_analyzes_due_ptz_scan_frames() -> None:
    now = [0.0]
    frames = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(12)]
    ptz = FakePTZController()

    class CameraStub:
        def open(self) -> bool:
            return True

        def read(self) -> np.ndarray | None:
            now[0] += 1
            return frames.pop(0) if frames else None

        def release(self) -> None:
            pass

    class DetectorStub:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame: np.ndarray) -> list[Detection]:
            del frame
            self.calls += 1
            return []

        def annotate(
            self,
            frame: np.ndarray,
            detections: list[Detection],
        ) -> np.ndarray:
            del detections
            return frame

    detector = DetectorStub()
    schedule = PTZScanSchedule(
        ptz,
        clock=lambda: now[0],
    )

    assert run_preview(
        CameraStub(),
        display=False,
        max_frames=12,
        detector=detector,
        ptz_scan=schedule,
    ) == 12
    assert detector.calls == 2
    assert ptz.moves == [-180, 45, 45]


def test_ptz_scan_target_detection_triggers_audio() -> None:
    from deterrent import DeterrentTrigger

    now = [0.0]

    class CameraStub:
        def open(self) -> bool:
            return True

        def read(self) -> np.ndarray | None:
            now[0] += 1
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    class DetectorStub:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame: np.ndarray) -> list[Detection]:
            del frame
            self.calls += 1
            if self.calls > 1:
                return []
            return [
                Detection(
                    class_name="dog",
                    confidence=0.95,
                    coordinates=(0, 0, 2, 2),
                )
            ]

        def annotate(
            self,
            frame: np.ndarray,
            detections: list[Detection],
        ) -> np.ndarray:
            del detections
            return frame

    class AudioStub:
        def __init__(self) -> None:
            self.play_count = 0
            self.stop_count = 0
            self.loop_values: list[bool] = []
            self.sequences: list[tuple[Path, ...]] = []
            self.is_playing = False

        def play(
            self,
            sound_path: str | Path,
            *,
            volume: float | None = None,
            loop: bool = False,
        ) -> None:
            del sound_path, volume
            self.play_count += 1
            self.loop_values.append(loop)
            self.is_playing = True

        def play_sequence(
            self,
            sound_paths: tuple[str | Path, ...],
            *,
            volume: float | None = None,
            duration_seconds: float,
        ) -> None:
            del volume, duration_seconds
            self.play_count += 1
            self.sequences.append(tuple(Path(path) for path in sound_paths))
            self.is_playing = True

        def stop(self) -> None:
            self.stop_count += 1
            self.is_playing = False

    audio = AudioStub()
    ptz = FakePTZController()
    detector = DetectorStub()
    trigger = DeterrentTrigger(
        audio,
        enabled=True,
        target_species=frozenset({"dog"}),
        default_sound_path="warning.wav",
        clock=lambda: now[0],
    )
    schedule = PTZScanSchedule(
        ptz,
        clock=lambda: now[0],
    )

    assert run_preview(
        CameraStub(),
        display=False,
        max_frames=307,
        detector=detector,
        trigger=trigger,
        ptz_scan=schedule,
        clock=lambda: now[0],
    ) == 307
    assert audio.play_count == 1
    assert audio.sequences == [config.DETERRENCE_SOUND_SEQUENCE]
    assert audio.stop_count == 2
    assert not audio.is_playing
    assert detector.calls == 2
    assert ptz.moves == [-180, 45]
