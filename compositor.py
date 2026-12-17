from __future__ import annotations
import numpy as np
from .pixel_font import draw_text

VIRTUAL_W, VIRTUAL_H = 320, 180


def _make_static_backdrop() -> np.ndarray:
    """Build procedural Doom techbase backdrop + classic bottom status bar (STBAR)."""
    bg = np.zeros((VIRTUAL_H, VIRTUAL_W, 3), dtype=np.uint8)
    rng = np.random.default_rng(666)

    # Top viewport (y=0..64): dark procedural UAC metal wall panels + subtle grain
    bg[:64] = (20, 22, 26)
    for px in range(0, VIRTUAL_W, 64):
        bg[:64, px : px + 1] = (12, 13, 16)
        bg[:64, px + 1 : px + 2] = (32, 35, 42)
    bg[1:2, :VIRTUAL_W] = (36, 40, 48)
    bg[62:64, :VIRTUAL_W] = (10, 10, 12)

    # Bottom status bar panel (y=64..180): classic mottled Doom concrete/steel
    bar_noise = rng.integers(-6, 7, (VIRTUAL_H - 64, VIRTUAL_W, 1), dtype=np.int16)
    bar_base = np.clip(74 + bar_noise, 40, 105).astype(np.uint8)
    bg[64:] = np.repeat(bar_base, 3, axis=2)

    # Status bar outer bevel
    bg[64:66, :] = (124, 124, 128)
    bg[178:180, :] = (34, 34, 38)

    # Left mugshot bay (x=12..96, y=72..172)
    _draw_recessed_box(bg, 12, 72, 84, 100, (18, 18, 22))
    # Right bottom dialogue bay (x=104..310, y=72..172)
    _draw_recessed_box(bg, 104, 72, 206, 100, (14, 15, 20))
    return bg


def _draw_recessed_box(
    canvas: np.ndarray, x: int, y: int, w: int, h: int, fill: tuple[int, int, int]
) -> None:
    canvas[y : y + h, x : x + w] = fill
    canvas[y : y + 2, x : x + w] = (32, 32, 36)
    canvas[y : y + h, x : x + 2] = (32, 32, 36)
    canvas[y + h - 2 : y + h, x : x + w] = (118, 118, 124)
    canvas[y : y + h, x + w - 2 : x + w] = (118, 118, 124)


def _wrap_words(words: list[str], max_chars: int = 31, max_lines: int = 6) -> list[str]:
    if not words:
        return []
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w[:max_chars]
    if cur:
        lines.append(cur)
    return lines[-max_lines:]


class FrameCompositor:
    def __init__(self, scale: int = 4) -> None:
        self.scale = scale
        self.base = _make_static_backdrop()

    def compose(
        self,
        face_rgba: np.ndarray,
        rms_norm: float,
        is_speaking: bool,
        visible_words: list[str],
        gasr_enabled: bool,
    ) -> np.ndarray:
        frame = self.base.copy()

        # Header HUD telemetry (top bar)
        draw_text(frame, 12, 10, "DOOMCAM // UAC COMMS", color=(190, 60, 50))
        status = "TX LIVE" if is_speaking else "STANDBY"
        status_col = (120, 235, 110) if is_speaking else (130, 138, 150)
        draw_text(frame, 230, 10, status, color=status_col)

        # Mini audio VU bar
        draw_text(frame, 12, 28, "MIC", color=(135, 142, 155))
        bars = int(round(rms_norm * 18))
        for i in range(18):
            bx = 36 + i * 5
            col = (48, 52, 60)
            if i < bars:
                col = (225, 65, 50) if i > 13 else (245, 198, 70) if i > 9 else (90, 220, 95)
            frame[28:35, bx : bx + 3] = col

        asr_tag = "ASR: SODA/GASR" if gasr_enabled else "ASR: MIC-SYNC ONLY"
        draw_text(frame, 12, 46, asr_tag, color=(105, 115, 130))

        # Scale 24x30 Doomguy 3x -> 72x90 inside mugshot bay (12..96, 72..172)
        face_3x = np.repeat(np.repeat(face_rgba, 3, axis=0), 3, axis=1)
        alpha = face_3x[:, :, 3] > 0
        fx, fy = 18, 77
        roi = frame[fy : fy + 90, fx : fx + 72]
        roi[alpha] = face_3x[:, :, :3][alpha]

        # Bottom-right LucasArts word-by-word dialogue panel
        draw_text(frame, 112, 78, "DOOMGUY:", color=(225, 92, 68))
        lines = _wrap_words(visible_words, max_chars=31, max_lines=6)
        if not lines:
            draw_text(frame, 112, 95, "...", color=(90, 95, 110))
        else:
            for idx, line in enumerate(lines):
                # Highlight the newest line in Indy yellow, older lines slightly softer
                col = (252, 232, 88) if idx == len(lines) - 1 else (235, 226, 185)
                draw_text(frame, 112, 94 + idx * 12, line, color=col)

        if self.scale > 1:
            return np.repeat(np.repeat(frame, self.scale, axis=0), self.scale, axis=1)
        return frame
