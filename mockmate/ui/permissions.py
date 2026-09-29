"""Epic 10 / Story 51: permission-only device checks.

Story 11 verified a *recorded clip* — decode the video, read the WAV, measure RMS.
The browser is the authority on whether a device is usable, so the app only has to
ask and observe. :data:`PROBE_JS` asks: it calls ``getUserMedia`` for the camera
and the microphone, immediately stops every track it opened, and reports what the
browser granted. Nothing is recorded, nothing is uploaded, and no clip is
inspected — the ``cv2``/``soundfile`` verification is off the UI path entirely.

This lives in ``ui/`` rather than ``capture/`` because a permission is a
presentation concern: the browser grants it, the browser reports it, and the
server never touches media to learn it.

**The one thing Python cannot test is the browser.** The assembled-panel tests
drive the handler with a synthetic probe result; they cannot prove the browser
really prompts or really grants. So :func:`parse_permission_result` is written to
be forgiving in the safe direction — anything it does not recognise becomes an
explicit "couldn't read the browser's answer, press the button again" state. It
never guesses ``GRANTED``, and it never unlocks Start on a value it did not
understand.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

#: Run before the Python handler; its return value arrives as the handler's args.
#: Each probe stops its own tracks immediately, so holding the button open leaves
#: no camera light on and no device locked. ``NotAllowedError`` is the browser
#: saying "you said no" (or the prompt was dismissed); anything else — no device,
#: insecure origin, another app holding the camera — is a different problem with a
#: different fix, so it gets its own token rather than being reported as denied.
PROBE_JS = """
async () => {
  const ask = async (constraints) => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      stream.getTracks().forEach((track) => track.stop());
      return "granted";
    } catch (err) {
      return err && err.name === "NotAllowedError" ? "denied" : "unavailable";
    }
  };
  return [await ask({ video: true }), await ask({ audio: true })];
}
"""


class PermissionState(str, Enum):
    """What the browser last said about one device."""

    UNKNOWN = "unknown"
    GRANTED = "granted"
    DENIED = "denied"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class DevicePermission:
    """One device's permission state plus the sentence to show for it."""

    state: PermissionState
    message: str


#: Nothing probed yet — the default, and the state Start is gated on.
NOT_CHECKED = DevicePermission(
    PermissionState.UNKNOWN,
    "not checked yet — press **Check camera & mic**",
)

#: The probe ran but its answer did not make sense. Deliberately *not* GRANTED:
#: an unreadable answer must never unlock the interview.
UNREADABLE = DevicePermission(
    PermissionState.UNKNOWN,
    "couldn't read the browser's answer — press **Check camera & mic** again",
)

_TOKENS: dict[str, tuple[PermissionState, str]] = {
    "granted": (PermissionState.GRANTED, "granted by the browser"),
    "denied": (
        PermissionState.DENIED,
        "permission denied — allow it in your browser's site settings, then check again",
    ),
    "unavailable": (
        PermissionState.UNAVAILABLE,
        "no device found, or the browser could not open it",
    ),
}


def _resolve(token: str) -> DevicePermission:
    entry = _TOKENS.get(token)
    if entry is None:
        return UNREADABLE
    state, message = entry
    return DevicePermission(state, message)


def _flatten(raw: tuple) -> list[str]:
    """Every string in a possibly-nested tuple, lowercased and trimmed."""
    out: list[str] = []
    for item in raw:
        if isinstance(item, (list, tuple)):
            out.extend(_flatten(item))
        elif isinstance(item, str):
            out.append(item.strip().lower())
    return out


def parse_permission_result(*raw: object) -> tuple[DevicePermission, DevicePermission]:
    """Turn the probe's return value into one :class:`DevicePermission` per device.

    Takes ``*raw`` because Gradio may hand the probe's list over either spread
    across the handler's arguments or as a single nested list; both flatten to
    the same ``[camera, microphone]`` pair. Anything shorter than two recognisable
    tokens is reported as :data:`UNREADABLE` for both devices.
    """
    values = _flatten(raw)
    if len(values) < 2:
        return UNREADABLE, UNREADABLE
    return _resolve(values[0]), _resolve(values[1])
