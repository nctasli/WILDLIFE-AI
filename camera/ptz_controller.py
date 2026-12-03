from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from onvif import ONVIFCamera
from zeep.exceptions import Fault

logger = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    host: str
    port: int = 2020
    username: str = ""
    password: str = ""


class TapoPTZController:
    """Reusable ONVIF PTZ controller for Tapo cameras (commonly port 2020)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._camera: ONVIFCamera | None = None
        self._media_service = None
        self._ptz_service = None
        self._profile_token: str | None = None
        self._config: CameraConfig | None = None
        self._device_info: dict[str, Any] = {}

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._camera is not None and self._ptz_service is not None and self._profile_token is not None

    @property
    def config(self) -> CameraConfig | None:
        with self._lock:
            return self._config

    def connect(self, host: str, port: int, username: str, password: str) -> dict[str, Any]:
        """Connect to the Tapo camera via ONVIF and initialize Media & PTZ services."""
        if not host or not username or not password:
            raise ValueError("Host, kullanıcı adı ve şifre boş bırakılamaz.")

        with self._lock:
            self.disconnect()
            try:
                cam = ONVIFCamera(host, int(port), username, password, adjust_time=True)
                media = cam.create_media_service()
                ptz = cam.create_ptz_service()

                profiles = media.GetProfiles()
                if not profiles:
                    raise RuntimeError("Kamerada ONVIF medya profili bulunamadı.")

                profile_token = profiles[0].token

                device_info: dict[str, Any] = {}
                try:
                    info = cam.devicemgmt.GetDeviceInformation()
                    device_info = {
                        "manufacturer": getattr(info, "Manufacturer", None),
                        "model": getattr(info, "Model", None),
                        "firmware_version": getattr(info, "FirmwareVersion", None),
                        "serial_number": getattr(info, "SerialNumber", None),
                    }
                except Exception as exc:
                    logger.warning("Cihaz bilgisi alınamadı: %s", exc)

                self._camera = cam
                self._media_service = media
                self._ptz_service = ptz
                self._profile_token = profile_token
                self._config = CameraConfig(host=host, port=int(port), username=username, password=password)
                self._device_info = device_info

                return {
                    "connected": True,
                    "host": host,
                    "port": int(port),
                    "profile_token": profile_token,
                    "device_info": device_info,
                }
            except Exception as exc:
                self.disconnect()
                raise ConnectionError(f"ONVIF bağlantısı başarısız ({host}:{port}): {exc}") from exc

    def disconnect(self) -> None:
        with self._lock:
            self._camera = None
            self._media_service = None
            self._ptz_service = None
            self._profile_token = None
            self._device_info = {}

    def _require_connected(self) -> tuple[Any, str]:
        if not self.is_connected or self._ptz_service is None or self._profile_token is None:
            raise RuntimeError("Kamera bağlı değil. Önce /api/connect ile bağlanın.")
        return self._ptz_service, self._profile_token

    @staticmethod
    def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
        return max(low, min(high, float(value)))

    def continuous_move(self, pan: float, tilt: float) -> dict[str, Any]:
        """Start continuous pan/tilt movement. Values in [-1.0, 1.0]."""
        pan = self._clamp(pan)
        tilt = self._clamp(tilt)

        with self._lock:
            ptz, token = self._require_connected()
            request = ptz.create_type("ContinuousMove")
            request.ProfileToken = token
            request.Velocity = {"PanTilt": {"x": pan, "y": tilt}}
            ptz.ContinuousMove(request)
            return {"action": "continuous_move", "pan": pan, "tilt": tilt}

    def relative_move(self, pan: float, tilt: float, speed: float = 0.5) -> dict[str, Any]:
        """Move by a relative offset. Falls back to timed ContinuousMove if RelativeMove is unsupported."""
        pan = self._clamp(pan)
        tilt = self._clamp(tilt)
        speed = self._clamp(speed, 0.1, 1.0)
        onvif_pan = -pan

        with self._lock:
            ptz, token = self._require_connected()
            try:
                request = ptz.create_type("RelativeMove")
                request.ProfileToken = token
                request.Translation = {"PanTilt": {"x": onvif_pan, "y": tilt}}
                request.Speed = {"PanTilt": {"x": speed, "y": speed}}
                ptz.RelativeMove(request)
                return {"action": "relative_move", "mode": "onvif_relative", "pan": pan, "tilt": tilt, "speed": speed}
            except (Fault, Exception) as exc:
                logger.info("RelativeMove desteklenmedi veya hata verdi (%s), zamanlı ContinuousMove kullanılıyor.", exc)
                # Fallback: convert translation magnitude into a brief continuous move
                vx = (1.0 if pan > 0 else -1.0) * speed if pan != 0 else 0.0
                vy = (1.0 if tilt > 0 else -1.0) * speed if tilt != 0 else 0.0
                duration = max(abs(pan), abs(tilt), 0.1) * 0.8
                self.continuous_move(vx, vy)
                time.sleep(min(duration, 1.5))
                self.stop()
                return {
                    "action": "relative_move",
                    "mode": "timed_continuous_fallback",
                    "pan": pan,
                    "tilt": tilt,
                    "speed": speed,
                    "duration": round(min(duration, 1.5), 2),
                }

    def stop(self) -> dict[str, Any]:
        """Stop all ongoing PTZ movement."""
        with self._lock:
            ptz, token = self._require_connected()
            request = ptz.create_type("Stop")
            request.ProfileToken = token
            request.PanTilt = True
            request.Zoom = True
            ptz.Stop(request)
            return {"action": "stop"}

    def get_status(self) -> dict[str, Any]:
        """Return device info and current PTZ position/status."""
        with self._lock:
            ptz, token = self._require_connected()
            position = None
            move_status = None
            try:
                status = ptz.GetStatus({"ProfileToken": token})
                pos = getattr(status, "Position", None)
                if pos and getattr(pos, "PanTilt", None):
                    position = {
                        "x": getattr(pos.PanTilt, "x", None),
                        "y": getattr(pos.PanTilt, "y", None),
                    }
                ms = getattr(status, "MoveStatus", None)
                if ms:
                    move_status = {
                        "pan_tilt": getattr(ms, "PanTilt", None),
                        "zoom": getattr(ms, "Zoom", None),
                    }
            except Exception as exc:
                logger.warning("PTZ durumu alınamadı: %s", exc)

            return {
                "connected": True,
                "host": self._config.host if self._config else None,
                "port": self._config.port if self._config else None,
                "profile_token": token,
                "device_info": self._device_info,
                "position": position,
                "move_status": move_status,
            }

    def get_presets(self) -> list[dict[str, Any]]:
        """List saved ONVIF presets."""
        with self._lock:
            ptz, token = self._require_connected()
            presets = ptz.GetPresets({"ProfileToken": token}) or []
            result = []
            for p in presets:
                result.append(
                    {
                        "token": getattr(p, "token", None),
                        "name": getattr(p, "Name", None) or getattr(p, "token", ""),
                    }
                )
            return result

    def goto_preset(self, preset_token: str, speed: float = 0.5) -> dict[str, Any]:
        """Move camera to a saved preset."""
        speed = self._clamp(speed, 0.1, 1.0)
        with self._lock:
            ptz, token = self._require_connected()
            request = ptz.create_type("GotoPreset")
            request.ProfileToken = token
            request.PresetToken = preset_token
            request.Speed = {"PanTilt": {"x": speed, "y": speed}}
            ptz.GotoPreset(request)
            return {"action": "goto_preset", "preset_token": preset_token, "speed": speed}

    def set_preset(self, name: str) -> dict[str, Any]:
        """Save current position as a new preset."""
        if not name.strip():
            raise ValueError("Preset adı boş olamaz.")
        with self._lock:
            ptz, token = self._require_connected()
            request = ptz.create_type("SetPreset")
            request.ProfileToken = token
            request.PresetName = name.strip()
            preset_token = ptz.SetPreset(request)
            return {"action": "set_preset", "name": name.strip(), "token": preset_token}

    def remove_preset(self, preset_token: str) -> dict[str, Any]:
        """Remove a saved preset."""
        with self._lock:
            ptz, token = self._require_connected()
            request = ptz.create_type("RemovePreset")
            request.ProfileToken = token
            request.PresetToken = preset_token
            ptz.RemovePreset(request)
            return {"action": "remove_preset", "token": preset_token}

    def move_degrees(
        self,
        pan_deg: float = 0.0,
        tilt_deg: float = 0.0,
        speed: float = 0.5,
        pan_deg_per_sec: float = 55.0,
        tilt_deg_per_sec: float = 40.0,
    ) -> dict[str, Any]:
        """Rotate camera by approximate degrees (e.g. +45 right, -45 left)."""
        pan_deg = max(-360.0, min(360.0, float(pan_deg)))
        tilt_deg = max(-120.0, min(120.0, float(tilt_deg)))
        speed = self._clamp(speed, 0.1, 1.0)

        if pan_deg == 0.0 and tilt_deg == 0.0:
            return {"action": "move_degrees", "pan_deg": 0.0, "tilt_deg": 0.0, "mode": "noop"}

        with self._lock:
            ptz, token = self._require_connected()
            pan_norm = self._clamp(-pan_deg / 180.0)
            tilt_norm = self._clamp(tilt_deg / 60.0)
            try:
                request = ptz.create_type("RelativeMove")
                request.ProfileToken = token
                request.Translation = {"PanTilt": {"x": pan_norm, "y": tilt_norm}}
                request.Speed = {"PanTilt": {"x": speed, "y": speed}}
                ptz.RelativeMove(request)
                return {
                    "action": "move_degrees",
                    "mode": "onvif_relative",
                    "pan_deg": pan_deg,
                    "tilt_deg": tilt_deg,
                    "speed": speed,
                }
            except (Fault, Exception) as exc:
                logger.info("RelativeMove başarısız (%s), derece bazlı zamanlı ContinuousMove kullanılıyor.", exc)
                vx = (1.0 if pan_deg > 0 else -1.0) * speed if pan_deg != 0 else 0.0
                vy = (1.0 if tilt_deg > 0 else -1.0) * speed if tilt_deg != 0 else 0.0

                t_pan = abs(pan_deg) / max(pan_deg_per_sec * speed, 1.0) if pan_deg != 0 else 0.0
                t_tilt = abs(tilt_deg) / max(tilt_deg_per_sec * speed, 1.0) if tilt_deg != 0 else 0.0
                duration = min(max(t_pan, t_tilt), 8.0)

                self.continuous_move(vx, vy)
                time.sleep(duration)
                self.stop()
                return {
                    "action": "move_degrees",
                    "mode": "timed_continuous_fallback",
                    "pan_deg": pan_deg,
                    "tilt_deg": tilt_deg,
                    "speed": speed,
                    "duration": round(duration, 2),
                }

    def get_rtsp_uri(self, stream: str = "stream1") -> str:
        """Return authenticated RTSP stream URI (stream1=HD, stream2=SD)."""
        with self._lock:
            self._require_connected()
            cfg = self._config
            assert cfg is not None
            user_enc = quote(cfg.username, safe="")
            pass_enc = quote(cfg.password, safe="")

            if stream in ("stream1", "stream2") and self._media_service is not None:
                try:
                    profiles = self._media_service.GetProfiles()
                    idx = 0 if stream == "stream1" else min(1, len(profiles) - 1)
                    uri_resp = self._media_service.GetStreamUri(
                        {
                            "StreamSetup": {
                                "Stream": "RTP-Unicast",
                                "Transport": {"Protocol": "RTSP"},
                            },
                            "ProfileToken": profiles[idx].token,
                        }
                    )
                    raw_uri = getattr(uri_resp, "Uri", None)
                    if raw_uri:
                        parts = urlsplit(raw_uri)
                        if "@" not in parts.netloc:
                            netloc = f"{user_enc}:{pass_enc}@{parts.netloc}"
                            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
                        return raw_uri
                except Exception as exc:
                    logger.warning("ONVIF GetStreamUri başarısız (%s), varsayılan Tapo RTSP yolu kullanılıyor.", exc)

            return f"rtsp://{user_enc}:{pass_enc}@{cfg.host}:554/{stream}"
