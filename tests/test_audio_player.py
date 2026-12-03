from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

import deterrent.audio_player as audio_player_module
from deterrent.audio_player import AudioPlayer
from deterrent import audio_worker


class FakeProcess:
    def __init__(self) -> None:
        self.stdout = io.StringIO("READY\n")
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        return 0 if self.returncode is None else self.returncode


def test_player_validates_file_volume_and_can_stop(tmp_path: Path) -> None:
    sound_file = tmp_path / "test.wav"
    sound_file.write_bytes(b"test")
    calls: list[tuple[list[str], dict[str, Any]]] = []
    process = FakeProcess()

    def start_process(command: list[str], **kwargs: Any) -> FakeProcess:
        calls.append((command, kwargs))
        return process

    player = AudioPlayer(max_volume=0.2, process_factory=start_process)
    player.play(sound_file, volume=0.2, loop=True)

    assert calls[0][0][-3:] == [str(sound_file), "0.2000", "1"]
    assert calls[0][1]["stdin"] is not None
    assert calls[0][1]["stdout"] is not None
    assert calls[0][1]["env"]["PYGAME_HIDE_SUPPORT_PROMPT"] == "1"
    assert player.is_playing
    player.stop()
    assert not player.is_playing
    assert process.terminated


def test_player_starts_a_timed_sequence_in_the_given_order(tmp_path: Path) -> None:
    first = tmp_path / "sound1.wav"
    second = tmp_path / "sound2.wav"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def start_process(command: list[str], **kwargs: Any) -> FakeProcess:
        calls.append((command, kwargs))
        return FakeProcess()

    player = AudioPlayer(process_factory=start_process)
    player.play_sequence((first, second), volume=0.2, duration_seconds=60)

    assert calls[0][0][-5:] == [
        "--sequence",
        "60.000",
        "0.2000",
        str(first),
        str(second),
    ]


def test_player_does_not_force_linux_audio_driver_on_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sound_file = tmp_path / "test.wav"
    sound_file.write_bytes(b"test")
    calls: list[dict[str, Any]] = []

    def start_process(_command: list[str], **kwargs: Any) -> FakeProcess:
        calls.append(kwargs)
        return FakeProcess()

    monkeypatch.delenv("SDL_AUDIODRIVER", raising=False)
    monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)
    monkeypatch.setattr(audio_player_module.platform, "system", lambda: "Windows")
    player = AudioPlayer(process_factory=start_process)

    player.play(sound_file)

    assert "SDL_AUDIODRIVER" not in calls[0]["env"]
    assert "SDL_VIDEODRIVER" not in calls[0]["env"]


def test_missing_file_is_reported(tmp_path: Path) -> None:
    player = AudioPlayer(process_factory=lambda *_args, **_kwargs: pytest.fail("worker must not start"))
    with pytest.raises(FileNotFoundError, match="Audio file does not exist"):
        player.play(tmp_path / "missing.wav")


def test_sequence_reports_missing_audio_files(tmp_path: Path) -> None:
    player = AudioPlayer(
        process_factory=lambda *_args, **_kwargs: pytest.fail("worker must not start")
    )
    with pytest.raises(FileNotFoundError, match="Audio file does not exist"):
        player.play_sequence(
            (tmp_path / "sound1.wav",),
            duration_seconds=60,
        )


def test_worker_dispatches_sequence_paths_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "sound1.wav"
    second = tmp_path / "sound2.wav"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    received: dict[str, Any] = {}

    def play_sequence(
        sound_paths: tuple[Path, ...],
        volume: float,
        duration_seconds: float,
    ) -> int:
        received["sound_paths"] = sound_paths
        received["volume"] = volume
        received["duration_seconds"] = duration_seconds
        return 0

    monkeypatch.setattr(audio_worker.platform, "system", lambda: "Windows")
    monkeypatch.setattr(audio_worker, "_play_pygame_sequence", play_sequence)

    assert audio_worker.main(
        ["--sequence", "60", "0.2", str(first), str(second)]
    ) == 0
    assert received == {
        "sound_paths": (first, second),
        "volume": 0.2,
        "duration_seconds": 60.0,
    }


def test_volume_cannot_exceed_configured_or_hard_limit(tmp_path: Path) -> None:
    sound_file = tmp_path / "test.wav"
    sound_file.write_bytes(b"test")
    with pytest.raises(ValueError, match="max_volume"):
        AudioPlayer(max_volume=0.3)

    player = AudioPlayer(max_volume=0.2, process_factory=lambda *_args, **_kwargs: pytest.fail("worker must not start"))
    with pytest.raises(ValueError, match="volume"):
        player.play(sound_file, volume=0.21)


def test_worker_start_failure_is_reported(tmp_path: Path) -> None:
    sound_file = tmp_path / "test.wav"
    sound_file.write_bytes(b"test")
    process = FakeProcess()
    process.stdout = io.StringIO("worker error\n")
    process.returncode = 1
    player = AudioPlayer(process_factory=lambda *_args, **_kwargs: process)

    with pytest.raises(RuntimeError, match="Audio worker failed"):
        player.play(sound_file)
    assert not player.is_playing


def test_worker_start_failure_includes_backend_error(tmp_path: Path) -> None:
    sound_file = tmp_path / "test.wav"
    sound_file.write_bytes(b"test")
    process = FakeProcess()
    process.stdout = io.StringIO("worker error\n")
    process.stderr = io.StringIO("pygame.error: Audio device unavailable")
    process.returncode = 1
    player = AudioPlayer(process_factory=lambda *_args, **_kwargs: process)

    with pytest.raises(RuntimeError, match="Audio device unavailable"):
        player.play(sound_file)


def test_worker_runtime_failure_is_reported(tmp_path: Path) -> None:
    sound_file = tmp_path / "test.wav"
    sound_file.write_bytes(b"test")
    process = FakeProcess()
    player = AudioPlayer(process_factory=lambda *_args, **_kwargs: process)
    player.play(sound_file)
    process.returncode = 1

    with pytest.raises(RuntimeError, match="Audio worker exited"):
        player.wait_until_finished(poll_interval_seconds=0.001)


def test_close_stops_current_process() -> None:
    process = FakeProcess()
    player = AudioPlayer(process_factory=lambda *_args, **_kwargs: process)
    sound_file = Path(__file__)
    player.play(sound_file)

    player.close()

    assert process.terminated
    assert not player.is_playing
