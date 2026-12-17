from __future__ import annotations
import random
import time
from dataclasses import dataclass
import numpy as np

# Doom-inspired color ramps (darkest -> brightest)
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

# 24x29 static base masks generated procedurally from facial geometry
FACE_W, FACE_H = 24, 30  # +1 row bottom margin for 1px jaw drop


def _build_procedural_head() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Procedurally generate the Doomguy head RGBA base (rows 0..28) using
    2D anatomical curvature normals, front-left lighting, and Bayer dithering.
    Returns (head_rgba, upper_mask, jaw_mask).
    """
    yy, xx = np.mgrid[0:29, 0:24].astype(np.float32)
    cx = 11.5

    # Silhouette half-width per row (domed cranium, ears, strong squared jaw)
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

    # Hair region: buzzcut dome + slightly tousled asymmetrical front bangs
    rng = np.random.default_rng(1993)
    hair_edge = 5.4 - 0.9 * np.exp(-((xx - 10.0) / 3.5) ** 2) + rng.uniform(-0.7, 0.7, (29, 24))
    hair_edge = np.where((xx <= 2.5) | (xx >= 20.5), 11.0, hair_edge)
    is_hair = silhouette & (yy <= hair_edge) & (~ears)

    # Outline detection (4-neighbor border inside silhouette)
    pad = np.pad(silhouette, 1, constant_values=False)
    is_border = silhouette & ~(
        pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    )

    # Procedural 3D-like normal lighting across the face
    nx = np.clip((xx - cx) / np.maximum(half_w, 1.0), -1.0, 1.0)
    ny = np.clip((yy - 14.0) / 14.0, -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - 0.55 * nx**2 - 0.35 * ny**2, 0.05, 1.0))

    # Front-left key light matching classic Doomguy shading
    light = np.clip(-0.32 * nx - 0.22 * ny + 0.88 * nz, 0.0, 1.0)

    # Anatomical relief sculpting: brow ridge, eye sockets, nose bridge, cheekbones, chin
    eye_socket_l = np.exp(-(((xx - 6.8) / 2.3) ** 2 + ((yy - 12.6) / 1.4) ** 2))
    eye_socket_r = np.exp(-(((xx - 16.2) / 2.3) ** 2 + ((yy - 12.6) / 1.4) ** 2))
    nose_bridge = np.exp(-(((xx - 11.5) / 1.1) ** 2 + ((yy - 15.0) / 3.2) ** 2))
    nose_under = np.exp(-(((xx - 11.5) / 1.6) ** 2 + ((yy - 18.7) / 0.8) ** 2))
    cheek_l = np.exp(-(((xx - 5.8) / 2.0) ** 2 + ((yy - 16.5) / 1.8) ** 2))
    cheek_r = np.exp(-(((xx - 17.2) / 2.0) ** 2 + ((yy - 16.5) / 1.8) ** 2))
    chin_bump = np.exp(-(((xx - 11.5) / 2.8) ** 2 + ((yy - 25.5) / 1.8) ** 2))
    brow_crease = np.exp(-(((xx - 11.5) / 4.5) ** 2 + ((yy - 8.2) / 0.65) ** 2))

    light = (
        light
        - 0.36 * (eye_socket_l + eye_socket_r)
        + 0.28 * nose_bridge
        - 0.30 * nose_under
        + 0.16 * (cheek_l + cheek_r)
        + 0.16 * chin_bump
        - 0.14 * brow_crease
    )
    light = np.where(ears, light * 0.62, light)
    light = np.clip(light, 0.0, 1.0)

    # Bayer ordered dither + texture grain for hair
    bayer = np.tile(BAYER2, (15, 12))[:29, :24]
    hair_noise = rng.uniform(-0.18, 0.18, (29, 24))

    rgba = np.zeros((29, 24, 4), dtype=np.uint8)

    # Paint skin
    skin_idx = np.clip(np.floor(light * (len(PAL_SKIN) - 0.15) + 0.28 * bayer).astype(int), 0, len(PAL_SKIN) - 1)
    rgba[silhouette] = np.concatenate([PAL_SKIN[skin_idx[silhouette]], np.full((silhouette.sum(), 1), 255, np.uint8)], axis=1)

    # Paint hair
    hair_l = np.clip(light * 0.95 + hair_noise + 0.18 * bayer, 0.0, 1.0)
    hair_idx = np.clip(np.floor(hair_l * (len(PAL_HAIR) - 0.1)).astype(int), 0, len(PAL_HAIR) - 1)
    rgba[is_hair] = np.concatenate([PAL_HAIR[hair_idx[is_hair]], np.full((is_hair.sum(), 1), 255, np.uint8)], axis=1)

    # Crisp dark pixel outline around jaw/ears/hair edge
    rgba[is_border & (yy >= 10), :3] = PAL_OUTLINE
    rgba[is_border & (yy < 10), :3] = PAL_HAIR[0]

    # Nose tip subtle shadow pixels
    rgba[18, 10:14, :3] = PAL_SKIN[1]
    rgba[17, 11:13, :3] = PAL_SKIN[6]

    upper_mask = yy < 21
    jaw_mask = yy >= 21
    return rgba, upper_mask, jaw_mask


@dataclass
class FaceState:
    gaze: int = 0            # -1 left, 0 center, +1 right
    blink: bool = False
    mouth: str = "closed"    # closed | slight | open | wide | round | grin
    brow: str = "normal"     # normal | angry | raised
    god_mode: bool = False


class ProceduralDoomFace:
    """Renders 24x30 RGBA Doomguy frames procedurally from FaceState."""

    def __init__(self) -> None:
        self.base_rgba, _, _ = _build_procedural_head()

    def render(self, state: FaceState) -> np.ndarray:
        frame = np.zeros((FACE_H, FACE_W, 4), dtype=np.uint8)
        jaw_drop = 1 if state.mouth in ("open", "wide", "round") else 0

        # Upper face (rows 0..20)
        frame[0:21] = self.base_rgba[0:21]
        # Lower jaw (rows 21..28 -> shifted down by jaw_drop)
        frame[21 + jaw_drop : 29 + jaw_drop] = self.base_rgba[21:29]
        if jaw_drop:
            # Fill 1px cheek continuity gap at row 21
            frame[21, 3:21] = self.base_rgba[21, 3:21]

        self._draw_brows(frame, state.brow)
        self._draw_eyes(frame, state.gaze, state.blink, state.god_mode)
        self._draw_mouth(frame, state.mouth, jaw_drop)
        return frame

    def _draw_brows(self, f: np.ndarray, brow: str) -> None:
        dark = (42, 24, 12, 255)
        mid = (70, 42, 22, 255)
        if brow == "angry":
            # Steep V-scowl
            f[9, 4:7] = dark
            f[10, 6:10] = dark
            f[9, 17:20] = dark
            f[10, 14:18] = dark
        elif brow == "raised":
            # Quizzical raised brow
            f[9, 4:8] = dark
            f[10, 8:10] = mid
            f[8, 16:20] = dark
            f[9, 14:17] = mid
        else:
            # Classic Doomguy determined asymmetric furrow
            f[10, 4:7] = dark
            f[11, 7:10] = dark
            f[9, 17:20] = dark
            f[10, 14:18] = dark

    def _draw_eyes(self, f: np.ndarray, gaze: int, blink: bool, god_mode: bool) -> None:
        if god_mode:
            gold = (255, 245, 130, 255)
            amber = (240, 175, 40, 255)
            f[12, 5:9] = amber
            f[13, 5:9] = gold
            f[12, 15:19] = amber
            f[13, 15:19] = gold
            return

        if blink:
            lid = (110, 60, 38, 255)
            lash = (38, 20, 10, 255)
            f[12, 5:9] = lid
            f[13, 5:9] = lash
            f[12, 15:19] = lid
            f[13, 15:19] = lash
            return

        shadow = (32, 20, 14, 255)
        sclera = (212, 212, 212, 255)
        sclera_dim = (158, 158, 158, 255)
        pupil = (20, 20, 24, 255)

        for ex in (5, 15):
            # Upper eye lid shadow
            f[12, ex : ex + 4] = shadow
            # Lower row: 4px aperture [sclera + 2px pupil]
            f[13, ex : ex + 4] = sclera
            if gaze < 0:
                f[13, ex : ex + 2] = pupil
                f[13, ex + 3] = sclera_dim
            elif gaze > 0:
                f[13, ex] = sclera_dim
                f[13, ex + 2 : ex + 4] = pupil
            else:
                f[13, ex + 1 : ex + 3] = pupil
            # Subtle lower eyelid highlight
            f[14, ex : ex + 4] = (*PAL_SKIN[4], 255)

    def _draw_mouth(self, f: np.ndarray, mouth: str, jaw_drop: int) -> None:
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


class DoomFaceAnimator:
    """Combines Doom st_stuff.c idle gaze hysteresis with Indiana Jones lip-sync."""

    def __init__(self) -> None:
        self.state = FaceState()
        now = time.monotonic()
        self._next_gaze_t = now + 0.8
        self._next_blink_t = now + 3.0
        self._blink_end_t = 0.0
        self._next_viseme_t = 0.0
        self._mood_end_t = 0.0
        self._viseme_idx = 0
        self._rng = random.Random(42)

    def update(self, rms_norm: float, is_speaking: bool, latest_text: str) -> FaceState:
        now = time.monotonic()

        # 1. Idle eye glance (st_stuff.c cadence: 0.5s to 1.6s)
        if now >= self._next_gaze_t:
            if is_speaking and self._rng.random() < 0.7:
                self.state.gaze = 0  # Look mostly at the camera while talking
            else:
                self.state.gaze = self._rng.choice([-1, 0, 0, 1])
            self._next_gaze_t = now + self._rng.uniform(0.5, 1.6)

        # 2. Periodic blink
        if not self.state.blink and now >= self._next_blink_t:
            self.state.blink = True
            self._blink_end_t = now + 0.11
            self._next_blink_t = now + self._rng.uniform(2.5, 5.5)
        elif self.state.blink and now >= self._blink_end_t:
            self.state.blink = False

        # 3. Reactive brow/expression hints from speech energy & punctuation
        stripped = latest_text.strip()
        if rms_norm > 0.85:
            self.state.brow = "angry"
            self._mood_end_t = now + 0.6
        elif stripped.endswith("?"):
            self.state.brow = "raised"
            self._mood_end_t = now + 1.0
        elif stripped.endswith("!") and not is_speaking:
            self.state.brow = "normal"
            self.state.mouth = "grin"
            self._mood_end_t = now + 0.9
        elif now >= self._mood_end_t:
            self.state.brow = "normal"

        # 4. LucasArts SCUMM stepped mouth cycle driven by real-time mic RMS
        if is_speaking:
            if now >= self._next_viseme_t:
                self._next_viseme_t = now + 0.075  # ~13.3 Hz retro lip-sync step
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
        else:
            if now >= self._mood_end_t:
                self.state.mouth = "closed"

        return self.state
