from __future__ import annotations
import json
import random
import re
import time
from dataclasses import dataclass
import numpy as np

PAL_OUTLINE = np.array([46, 18, 12], dtype=np.uint8)
PAL_HAIR = np.array(
    [
        [36, 22, 10],
        [58, 36, 18],
        [82, 52, 26],
        [108, 70, 38],
        [136, 90, 50],
    ],
    dtype=np.uint8,
)
PAL_SKIN = np.array(
    [
        [98, 48, 28],
        [134, 72, 46],
        [168, 98, 66],
        [198, 124, 88],
        [222, 152, 114],
        [238, 178, 142],
        [248, 204, 168],
    ],
    dtype=np.uint8,
)

BAYER2 = np.array([[0, 2], [3, 1]], dtype=np.float32) / 4.0
FACE_W, FACE_H = 24, 30


def _build_procedural_head() -> np.ndarray:
    yy, xx = np.mgrid[0:29, 0:24].astype(np.float32)
    cx = 11.5
    half_w = np.array(
        [
            6.2, 7.8, 8.8, 9.6, 10.0, 10.2, 10.2, 10.2, 10.2, 10.2,
            10.2, 10.2, 10.1, 10.0, 9.9, 9.8, 9.7, 9.5, 9.3, 9.0,
            8.7, 8.4, 8.0, 7.5, 6.9, 6.1, 5.2, 4.1, 3.0,
        ],
        dtype=np.float32,
    )[:, None]

    inside = np.abs(xx - cx) <= half_w
    ears = ((yy >= 11) & (yy <= 16)) & ((xx <= 1) | (xx >= 22))
    silhouette = inside | ears

    rng = np.random.default_rng(1993)
    hair_edge = 5.4 - 0.9 * np.exp(-((xx - 10.0) / 3.5) ** 2) + rng.uniform(-0.7, 0.7, (29, 24))
    hair_edge = np.where((xx <= 2.5) | (xx >= 20.5), 11.0, hair_edge)
    is_hair = silhouette & (yy <= hair_edge) & (~ears)

    pad = np.pad(silhouette, 1, constant_values=False)
    is_border = silhouette & ~(
        pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    )

    nx = np.clip((xx - cx) / np.maximum(half_w, 1.0), -1.0, 1.0)
    ny = np.clip((yy - 14.0) / 14.0, -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - 0.55 * nx**2 - 0.35 * ny**2, 0.05, 1.0))

    light = np.clip(-0.32 * nx - 0.22 * ny + 0.88 * nz, 0.0, 1.0)

    eye_socket_l = np.exp(-(((xx - 6.8) / 2.3) ** 2 + ((yy - 12.6) / 1.4) ** 2))
    eye_socket_r = np.exp(-(((xx - 16.2) / 2.3) ** 2 + ((yy - 12.6) / 1.4) ** 2))
    nose_bridge = np.exp(-(((xx - 11.5) / 1.1) ** 2 + ((yy - 15.0) / 3.2) ** 2))
    nose_under = np.exp(-(((xx - 11.5) / 1.6) ** 2 + ((yy - 18.7) / 0.8) ** 2))
    cheek_l = np.exp(-(((xx - 5.8) / 2.0) ** 2 + ((yy - 16.5) / 1.8) ** 2))
    cheek_r = np.exp(-(((xx - 17.2) / 2.0) ** 2 + ((yy - 16.5) / 1.8) ** 2))
    chin_bump = np.exp(-(((xx - 11.5) / 2.8) ** 2 + ((yy - 25.5) / 1.8) ** 2))
    brow_crease = np.exp(-(((xx - 11.5) / 4.5) ** 2 + ((yy - 8.2) / 0.65) ** 2))

    light = np.clip(
        light
        - 0.36 * (eye_socket_l + eye_socket_r)
        + 0.28 * nose_bridge
        - 0.30 * nose_under
        + 0.16 * (cheek_l + cheek_r)
        + 0.16 * chin_bump
        - 0.14 * brow_crease,
        0.0,
        1.0,
    )
    light = np.where(ears, light * 0.62, light)

    bayer = np.tile(BAYER2, (15, 12))[:29, :24]
    hair_noise = rng.uniform(-0.18, 0.18, (29, 24))
    rgba = np.zeros((29, 24, 4), dtype=np.uint8)

    skin_idx = np.clip(np.floor(light * (len(PAL_SKIN) - 0.15) + 0.28 * bayer).astype(int), 0, len(PAL_SKIN) - 1)
    rgba[silhouette] = np.concatenate([PAL_SKIN[skin_idx[silhouette]], np.full((silhouette.sum(), 1), 255, np.uint8)], axis=1)

    hair_l = np.clip(light * 0.95 + hair_noise + 0.18 * bayer, 0.0, 1.0)
    hair_idx = np.clip(np.floor(hair_l * (len(PAL_HAIR) - 0.1)).astype(int), 0, len(PAL_HAIR) - 1)
    rgba[is_hair] = np.concatenate([PAL_HAIR[hair_idx[is_hair]], np.full((is_hair.sum(), 1), 255, np.uint8)], axis=1)

    rgba[is_border & (yy >= 10), :3] = PAL_OUTLINE
    rgba[is_border & (yy < 10), :3] = PAL_HAIR[0]
    rgba[18, 10:14, :3] = PAL_SKIN[1]
    rgba[17, 11:13, :3] = PAL_SKIN[6]
    return rgba


@dataclass
class FaceState:
    gaze: int = 0            # -1 left, 0 center, +1 right
    blink: bool = False
    mouth: str = "closed"    # closed | slight | open | wide | round | grin
    brow: str = "normal"     # normal | angry | raised
    god_mode: bool = False
    ouch: bool = False


class ProceduralDoomFace:
    def __init__(self) -> None:
        self.base_rgba = _build_procedural_head()

    def render(self, state: FaceState) -> np.ndarray:
        frame = np.zeros((FACE_H, FACE_W, 4), dtype=np.uint8)
        jaw_drop = 1 if state.mouth in ("open", "wide", "round") else 0

        frame[0:21] = self.base_rgba[0:21]
        frame[21 + jaw_drop : 29 + jaw_drop] = self.base_rgba[21:29]
        if jaw_drop:
            frame[21, 3:21] = self.base_rgba[21, 3:21]

        self._draw_brows(frame, "raised" if state.ouch else state.brow)
        self._draw_eyes(frame, state.gaze, state.blink, state.god_mode, state.ouch)
        self._draw_mouth(frame, "round" if state.ouch else state.mouth)
        return frame

    def _draw_brows(self, f: np.ndarray, brow: str) -> None:
        dark = (42, 24, 12, 255)
        mid = (70, 42, 22, 255)
        if brow == "angry":
            f[9, 4:7] = dark
            f[10, 6:10] = dark
            f[9, 17:20] = dark
            f[10, 14:18] = dark
        elif brow == "raised":
            f[8, 4:8] = dark
            f[9, 8:10] = mid
            f[8, 16:20] = dark
            f[9, 14:17] = mid
        else:
            f[10, 4:7] = dark
            f[11, 7:10] = dark
            f[9, 17:20] = dark
            f[10, 14:18] = dark

    def _draw_eyes(self, f: np.ndarray, gaze: int, blink: bool, god_mode: bool, ouch: bool) -> None:
        if god_mode:
            gold = (255, 245, 130, 255)
            amber = (240, 175, 40, 255)
            f[12, 5:9] = amber
            f[13, 5:9] = gold
            f[12, 15:19] = amber
            f[13, 15:19] = gold
            return

        if blink and not ouch:
            f[12, 5:9] = (110, 60, 38, 255)
            f[13, 5:9] = (38, 20, 10, 255)
            f[12, 15:19] = (110, 60, 38, 255)
            f[13, 15:19] = (38, 20, 10, 255)
            return

        shadow = (32, 20, 14, 255)
        sclera = (224, 224, 224, 255) if ouch else (212, 212, 212, 255)
        sclera_dim = (158, 158, 158, 255)
        pupil = (20, 20, 24, 255)

        for ex in (5, 15):
            if ouch:
                f[11, ex : ex + 4] = shadow
                f[12, ex : ex + 4] = sclera
                f[12, ex + 1 : ex + 3] = pupil
                f[13, ex : ex + 4] = sclera
                f[13, ex + 1 : ex + 3] = pupil
            else:
                f[12, ex : ex + 4] = shadow
                f[13, ex : ex + 4] = sclera
                if gaze < 0:
                    f[13, ex : ex + 2] = pupil
                    f[13, ex + 3] = sclera_dim
                elif gaze > 0:
                    f[13, ex] = sclera_dim
                    f[13, ex + 2 : ex + 4] = pupil
                else:
                    f[13, ex + 1 : ex + 3] = pupil
                f[14, ex : ex + 4] = (*PAL_SKIN[4], 255)

    def _draw_mouth(self, f: np.ndarray, mouth: str) -> None:
        cavity = (28, 10, 8, 255)
        tongue = (150, 56, 48, 255)
        teeth = (228, 218, 206, 255)
        lip_dark = (104, 52, 32, 255)
        lip_hi = (*PAL_SKIN[4], 255)

        if mouth == "closed":
            f[22, 9:15] = lip_dark
            f[23, 10:14] = lip_hi
        elif mouth == "slight":
            f[22, 9:15] = cavity
            f[22, 10:14] = teeth
            f[23, 10:14] = lip_dark
        elif mouth == "open":
            f[21, 9:15] = teeth
            f[22, 9:15] = cavity
            f[23, 10:14] = tongue
            f[24, 10:14] = lip_hi
        elif mouth == "wide":
            f[21, 8:16] = teeth
            f[22, 8:16] = cavity
            f[23, 8:16] = cavity
            f[23, 10:14] = tongue
            f[24, 9:15] = lip_hi
        elif mouth == "round":
            f[21, 10:14] = lip_dark
            f[22, 10:14] = cavity
            f[23, 10:14] = cavity
            f[24, 10:14] = lip_hi
        elif mouth == "grin":
            f[21, 8:16] = lip_dark
            f[22, 8:16] = teeth
            f[23, 9:15] = lip_hi


DEFAULT_VOICE_TRIGGERS: list[tuple[str, str]] = [
    (r"\b(iddqd|god mode|activate god)\b", "god_on"),
    (r"\b(mortal|disable god|normal mode)\b", "god_off"),
    (r"\b(rip and tear|hell yeah|awesome|nailed it)\b", "grin"),
    (r"\b(whoa|oh no|what the|ouch)\b", "ouch"),
    (r"\b(angry|unbelievable|broken|damn)\b", "angry"),
    (r"\b(clear screen|clear text)\b", "clear_text"),
]


class VoiceTriggerEngine:
    """Matches incoming ASR phrases against trigger actions with cooldown debouncing."""

    def __init__(self, rules_path: str | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self._rules: list[tuple[re.Pattern[str], str]] = []
        self._cooldowns: dict[str, float] = {}
        self._last_tail = "" 

        raw_rules = DEFAULT_VOICE_TRIGGERS
        if rules_path:
            with open(rules_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            raw_rules = [(item["pattern"], item["action"]) for item in data]

        for pat, act in raw_rules:
            self._rules.append((re.compile(pat, re.IGNORECASE), act))

    def scan(self, text: str) -> list[str]:
        if not self.enabled or not text:
            self._last_tail = ""
            return []
        tail = " ".join(text.split()[-8:])
        if tail == self._last_tail:
            return []
        self._last_tail = tail
        now = time.monotonic()
        actions: list[str] = []
        for pat, act in self._rules:
            if pat.search(tail):
                if now >= self._cooldowns.get(act, 0.0):
                    self._cooldowns[act] = now + 4.0
                    actions.append(act)
        return actions


class DoomFaceAnimator:
    def __init__(self) -> None:
        self.state = FaceState()
        now = time.monotonic()
        self._next_gaze_t = now + 0.8
        self._next_blink_t = now + 3.0
        self._blink_end_t = 0.0
        self._next_viseme_t = 0.0
        self._mood_end_t = 0.0
        self._ouch_end_t = 0.0
        self._grin_end_t = 0.0
        self._viseme_idx = 0
        self._rng = random.Random(42)

        self.angry_lock = False
        self.gaze_override: int | None = None

    def trigger(self, action: str, god_duration: float | None = None) -> None:
        now = time.monotonic()
        if action == "toggle_god":
            self.state.god_mode = not self.state.god_mode
        elif action == "god_on":
            self.state.god_mode = True
            if god_duration:
                self._mood_end_t = max(self._mood_end_t, now + god_duration)
        elif action == "god_off":
            self.state.god_mode = False
        elif action == "toggle_angry":
            self.angry_lock = not self.angry_lock
        elif action == "angry":
            self.state.brow = "angry"
            self._mood_end_t = now + 2.4
        elif action == "grin":
            self.state.mouth = "grin"
            self._grin_end_t = now + 1.8
        elif action == "ouch":
            self.state.ouch = True
            self._ouch_end_t = now + 1.3
        elif action == "gaze_left":
            self.gaze_override = -1
        elif action == "gaze_center":
            self.gaze_override = 0
        elif action == "gaze_right":
            self.gaze_override = 1
        elif action == "gaze_auto":
            self.gaze_override = None

    def update(self, rms_norm: float, is_speaking: bool, latest_text: str) -> FaceState:
        now = time.monotonic()

        if self.gaze_override is not None:
            self.state.gaze = self.gaze_override
        elif now >= self._next_gaze_t:
            if is_speaking and self._rng.random() < 0.72:
                self.state.gaze = 0
            else:
                self.state.gaze = self._rng.choice([-1, 0, 0, 1])
            self._next_gaze_t = now + self._rng.uniform(0.5, 1.6)

        if not self.state.blink and now >= self._next_blink_t:
            self.state.blink = True
            self._blink_end_t = now + 0.11
            self._next_blink_t = now + self._rng.uniform(2.5, 5.5)
        elif self.state.blink and now >= self._blink_end_t:
            self.state.blink = False

        if self.state.ouch and now >= self._ouch_end_t:
            self.state.ouch = False

        stripped = latest_text.strip()
        if self.angry_lock or rms_norm > 0.85:
            self.state.brow = "angry"
            if not self.angry_lock:
                self._mood_end_t = now + 0.6
        elif stripped.endswith("?"):
            self.state.brow = "raised"
            self._mood_end_t = now + 1.0
        elif now >= self._mood_end_t:
            self.state.brow = "normal"

        if is_speaking:
            if now >= self._next_viseme_t:
                self._next_viseme_t = now + 0.075
                self._viseme_idx = (self._viseme_idx + 1) % 4
                last_char = stripped[-1].lower() if stripped else ""
                if rms_norm > 0.62:
                    self.state.mouth = "wide" if self._viseme_idx != 2 else "open"
                elif last_char in ("o", "u", "w"):
                    self.state.mouth = "round"
                elif rms_norm > 0.30:
                    self.state.mouth = ("open", "slight", "wide", "slight")[self._viseme_idx]
                else:
                    self.state.mouth = ("slight", "closed", "slight", "open")[self._viseme_idx]
        elif now < self._grin_end_t or (stripped.endswith("!") and now < self._mood_end_t):
            self.state.mouth = "grin"
        else:
            self.state.mouth = "closed"

        return self.state
