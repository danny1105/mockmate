"""Epic 10 / Story 51: permission-only device checks.

Story 11 verified a *recorded clip*; the browser is the authority on whether a
device is usable, so the app only has to ask and observe. :data:`PROBE_JS` asks
with ``getUserMedia``, immediately stops every track it opened, and reports what
the browser granted — nothing is recorded, no clip is inspected. It lives in
``ui/`` not ``capture/``: a permission is a presentation concern.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

# THE JS-RETURN CONTRACT (verified against Gradio 6.28, see Story 51a)
# ---------------------------------------------------------------------
# A ``js=`` return is NOT handed to the Python handler as a free argument:
# Gradio makes it the request's ``data`` array, which maps *positionally onto the
# handler's declared ``inputs`` components*. Three consequences, each confirmed
# against the installed Gradio rather than assumed:
#
# 1. ``inputs=None`` DISCARDS the payload — the handler is called with zero
#    arguments. That was the original bug: the probe worked in the browser and
#    the app still said "couldn't read the browser's answer", because nothing
#    reached the handler.
# 2. So the handler MUST declare at least one input. We declare exactly one
#    hidden input and send a single self-describing JSON string, so the two
#    devices never depend on positional order.
# 3. With one declared input, the frontend wraps a bare string into ``[string]``
#    before sending, so a lone string arrives intact. That is what we return.
#
# Payload: ``{"v": 1, "camera": <token>, "mic": <token>}``, where each token is
# "granted", "denied", or "unavailable". ``v`` lets the wire format change later
# without a stale browser tab silently mis-parsing.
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
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return JSON.stringify({ v: 1, camera: "unavailable", mic: "unavailable" });
  }
  return JSON.stringify({
    v: 1,
    camera: await ask({ video: true }),
    mic: await ask({ audio: true }),
  });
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

#: The probe ran but its answer did not make sense — never GRANTED.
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


def _resolve(token: object) -> DevicePermission:
    """Map one probe token onto a permission, defaulting to :data:`UNREADABLE`."""
    entry = _TOKENS.get(token.strip().lower()) if isinstance(token, str) else None
    if entry is None:
        return UNREADABLE
    state, message = entry
    return DevicePermission(state, message)


def parse_permission_result(payload: object) -> tuple[DevicePermission, DevicePermission]:
    """Turn the probe's JSON string into one :class:`DevicePermission` per device.

    ``payload`` is whatever Gradio delivered to the handler's single declared
    input. Malformed/empty/unrecognised yields :data:`UNREADABLE` for both —
    never ``GRANTED``. The two resolve independently, so one garbled token
    cannot hide a real result for the other.
    """
    try:
        report = json.loads(payload) if isinstance(payload, str) else payload
    except ValueError:
        return UNREADABLE, UNREADABLE
    if not isinstance(report, dict):
        return UNREADABLE, UNREADABLE
    return _resolve(report.get("camera")), _resolve(report.get("mic"))
