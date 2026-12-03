"""Cross-platform audio playback worker.

On Linux (Raspberry Pi headless): uses ``aplay`` (ALSA) – no SDL/X11 needed.
On Windows / macOS: uses pygame, which requires a sound device but no display.
"""

from __future__ import annotations

import math
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path


def _play_linux_alsa(sound_path: Path, volume: float, loop: bool) -> int:
    """Play audio via ALSA/PulseAudio asynchronously – works headless on Raspberry Pi."""
    if shutil.which("play"):
        cmd = ["play", "-q", "-v", f"{volume:.4f}", str(sound_path)]
    elif shutil.which("aplay"):
        cmd = ["aplay", str(sound_path)]
    elif shutil.which("paplay"):
        cmd = ["paplay", str(sound_path)]
    else:
        print(
            "No audio backend found (play/aplay/paplay). Install alsa-utils.",
            file=sys.stderr,
        )
        return 1

    stop_requested = False
    proc: subprocess.Popen[bytes] | None = None

    def _terminate_child(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        if proc is not None and proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGTERM, _terminate_child)

    ready_reported = False
    while not stop_requested:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
        if not ready_reported:
            # Give the backend a moment to fail immediately on a missing audio device.
            time.sleep(0.1)
            early_exit = proc.poll()
            if early_exit is not None and early_exit != 0:
                return early_exit
            print("READY", flush=True)
            ready_reported = True

        return_code = proc.wait()
        if stop_requested:
            return 0
        if return_code != 0 or not loop:
            return return_code
    return 0


def _play_pygame(sound_path: Path, volume: float, loop: bool) -> int:
    """Play audio via pygame (Windows / macOS)."""
    import pygame

    try:
        pygame.mixer.init()
        sound = pygame.mixer.Sound(str(sound_path))
        sound.set_volume(volume)
        channel = pygame.mixer.find_channel(force=False)
        if channel is None:
            raise RuntimeError("No free audio channel is available.")
        channel.play(sound, loops=-1 if loop else 0)
        print("READY", flush=True)
        while channel.get_busy():
            time.sleep(0.05)
    except (pygame.error, RuntimeError):
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        if pygame.mixer.get_init():
            pygame.mixer.quit()
    return 0


def _play_linux_sequence(
    sound_paths: tuple[Path, ...],
    volume: float,
    duration_seconds: float,
) -> int:
    if shutil.which("play"):
        backend = "play"
    elif shutil.which("aplay"):
        backend = "aplay"
    elif shutil.which("paplay"):
        backend = "paplay"
    else:
        print(
            "No audio backend found (play/aplay/paplay). Install alsa-utils.",
            file=sys.stderr,
        )
        return 1

    def command_for(path: Path) -> list[str]:
        if backend == "play":
            return ["play", "-q", "-v", f"{volume:.4f}", str(path)]
        return [backend, str(path)]

    deadline = time.monotonic() + duration_seconds
    stop_requested = False
    proc: subprocess.Popen[bytes] | None = None

    def _terminate_child(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        if proc is not None and proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGTERM, _terminate_child)
    ready_reported = False
    while not stop_requested and time.monotonic() < deadline:
        for sound_path in sound_paths:
            remaining = deadline - time.monotonic()
            if stop_requested or remaining <= 0:
                break
            proc = subprocess.Popen(
                command_for(sound_path),
                stdin=subprocess.DEVNULL,
            )
            if not ready_reported:
                time.sleep(min(0.1, remaining))
                early_exit = proc.poll()
                if early_exit is not None and early_exit != 0:
                    return early_exit
                print("READY", flush=True)
                ready_reported = True
            try:
                return_code = proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
                return 0
            if stop_requested:
                return 0
            if return_code != 0:
                return return_code
    return 0


def _play_pygame_sequence(
    sound_paths: tuple[Path, ...],
    volume: float,
    duration_seconds: float,
) -> int:
    import pygame

    try:
        pygame.mixer.init()
        sounds = [pygame.mixer.Sound(str(path)) for path in sound_paths]
        for sound in sounds:
            sound.set_volume(volume)
        channel = pygame.mixer.find_channel(force=False)
        if channel is None:
            raise RuntimeError("No free audio channel is available.")

        deadline = time.monotonic() + duration_seconds
        index = 0
        ready_reported = False
        while time.monotonic() < deadline:
            channel.play(sounds[index])
            if not ready_reported:
                print("READY", flush=True)
                ready_reported = True
            index = (index + 1) % len(sounds)
            while channel.get_busy() and time.monotonic() < deadline:
                time.sleep(0.02)
        channel.stop()
    except (pygame.error, RuntimeError):
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        if pygame.mixer.get_init():
            pygame.mixer.quit()
    return 0


def main(arguments: list[str] | None = None) -> int:
    args = sys.argv[1:] if arguments is None else arguments
    if args and args[0] == "--sequence":
        if len(args) < 4:
            print(
                "Usage: audio_worker.py --sequence <duration> <volume> <sound1> [sound2 ...]",
                file=sys.stderr,
            )
            return 2
        duration_seconds = float(args[1])
        volume = float(args[2])
        sound_paths = tuple(Path(path) for path in args[3:])
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            print("Sequence duration must be finite and greater than zero.", file=sys.stderr)
            return 2
        if not 0.0 < volume <= 0.25:
            print("Worker volume must be greater than 0 and at most 0.25.", file=sys.stderr)
            return 2
        for sound_path in sound_paths:
            if not sound_path.is_file():
                print(f"Audio file does not exist: {sound_path}", file=sys.stderr)
                return 2

        if platform.system() == "Linux":
            return _play_linux_sequence(sound_paths, volume, duration_seconds)
        return _play_pygame_sequence(sound_paths, volume, duration_seconds)

    if len(args) not in (2, 3):
        print("Usage: audio_worker.py <sound-path> <volume> [loop]", file=sys.stderr)
        return 2

    sound_path = Path(args[0])
    volume = float(args[1])
    loop_arg = args[2] if len(args) == 3 else "0"
    if loop_arg not in {"0", "1"}:
        print("Loop must be 0 or 1.", file=sys.stderr)
        return 2
    loop = loop_arg == "1"

    if not sound_path.is_file():
        print(f"Audio file does not exist: {sound_path}", file=sys.stderr)
        return 2
    if not 0.0 < volume <= 0.25:
        print("Worker volume must be greater than 0 and at most 0.25.", file=sys.stderr)
        return 2

    if platform.system() == "Linux":
        return _play_linux_alsa(sound_path, volume, loop)
    else:
        return _play_pygame(sound_path, volume, loop)


if __name__ == "__main__":
    raise SystemExit(main())
