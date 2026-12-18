from __future__ import annotations
import numpy as np
from PIL import Image
from .pixel_font import draw_text, measure_text


def _fit_sprite_nearest(
    sprite_rgba: np.ndarray, max_w: int, max_h: int
) -> np.ndarray:
    sh, sw, _ = sprite_rgba.shape
    int_scale = min(max_w // sw, max_h // sh)
    if int_scale >= 1:
        return np.repeat(np.repeat(sprite_rgba, int_scale, axis=0), int_scale, axis=1)
    ratio = min(max_w / sw, max_h / sh)
    nw, nh = max(1, int(round(sw * ratio))), max(1, int(round(sh * ratio)))
    resized = Image.fromarray(sprite_rgba).resize((nw, nh), Image.Resampling.NEAREST)
    return np.array(resized, dtype=np.uint8)


def _alpha_blit(canvas: np.ndarray, sprite_rgba: np.ndarray, x: int, y: int) -> None:
    sh, sw, _ = sprite_rgba.shape
    ch, cw, _ = canvas.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(cw, x + sw), min(ch, y + sh)
    if x0 >= x1 or y0 >= y1:
        return
    sub = sprite_rgba[y0 - y : y1 - y, x0 - x : x1 - x]
    alpha = sub[:, :, 3] > 20
    canvas[y0:y1, x0:x1][alpha] = sub[:, :, :3][alpha]


def _make_portrait_backdrop(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - w * 0.5) / (w * 0.65)
    dy = (yy - h * 0.44) / (h * 0.65)
    vig = np.clip(1.0 - 0.55 * (dx * dx + dy * dy), 0.25, 1.0)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = np.round(14 * vig).astype(np.uint8)
    bg[:, :, 1] = np.round(15 * vig).astype(np.uint8)
    bg[:, :, 2] = np.round(20 * vig).astype(np.uint8)
    return bg


def _make_statusbar_backdrop() -> np.ndarray:
    w, h = 320, 180
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(666)
    bg[:64] = (20, 22, 26)
    for px in range(0, w, 64):
        bg[:64, px : px + 1] = (12, 13, 16)
        bg[:64, px + 1 : px + 2] = (32, 35, 42)
    bg[1:2, :w] = (36, 40, 48)
    bg[62:64, :w] = (10, 10, 12)

    bar_noise = rng.integers(-6, 7, (h - 64, w, 1), dtype=np.int16)
    bar_base = np.clip(74 + bar_noise, 40, 105).astype(np.uint8)
    bg[64:] = np.repeat(bar_base, 3, axis=2)
    bg[64:66, :] = (124, 124, 128)
    bg[178:180, :] = (34, 34, 38)

    _draw_recessed_box(bg, 12, 72, 84, 100, (18, 18, 22))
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
    def __init__(
        self,
        layout: str = "portrait",
        scale: int | None = None,
        pad_landscape: bool = False,
    ) -> None:
        self.layout = layout
        self.pad_landscape = pad_landscape
        if layout == "portrait":
            self.vw, self.vh = 192, 240
            self.scale = scale if scale is not None else 3  # 576x720 default
            self.base = _make_portrait_backdrop(self.vw, self.vh)
        elif layout == "statusbar":
            self.vw, self.vh = 320, 180
            self.scale = scale if scale is not None else 4  # 1280x720 default
            self.base = _make_statusbar_backdrop()
        else:
            raise ValueError(f"Unknown layout: {layout}")

        self.out_w = self.vw * self.scale
        self.out_h = self.vh * self.scale
        if self.pad_landscape and self.layout == "portrait":
            self.out_w = max(self.out_w, int(round(self.out_h * 16 / 9 / 16)) * 16)

    def compose(
        self,
        face_rgba: np.ndarray,
        rms_norm: float,
        is_speaking: bool,
        visible_words: list[str],
        current_word: str,
        gasr_enabled: bool,
        show_text: bool = True,
        show_hud: bool = False,
        god_mode: bool = False,
    ) -> np.ndarray:
        frame = self.base.copy()

        if self.layout == "portrait":
            self._compose_portrait(
                frame, face_rgba, is_speaking, current_word, show_text, show_hud, god_mode
            )
        else:
            self._compose_statusbar(
                frame, face_rgba, rms_norm, is_speaking, visible_words, gasr_enabled, show_text
            )

        scaled = (
            np.repeat(np.repeat(frame, self.scale, axis=0), self.scale, axis=1)
            if self.scale > 1
            else frame
        )
        if self.pad_landscape and self.layout == "portrait":
            sh, sw, _ = scaled.shape
            if self.out_w > sw:
                padded = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)
                x0 = (self.out_w - sw) // 2
                padded[:, x0 : x0 + sw] = scaled
                return padded
        return scaled

    def _compose_portrait(
        self,
        frame: np.ndarray,
        face_rgba: np.ndarray,
        is_speaking: bool,
        current_word: str,
        show_text: bool,
        show_hud: bool,
        god_mode: bool,
    ) -> None:
        # Subtle gold ambient tint when God Mode is active
        if god_mode:
            frame[:, :, 0] = np.clip(frame[:, :, 0].astype(np.int16) + 18, 0, 255).astype(np.uint8)
            frame[:, :, 1] = np.clip(frame[:, :, 1].astype(np.int16) + 12, 0, 255).astype(np.uint8)

        # Talking head centered in portrait dimensions
        head = _fit_sprite_nearest(face_rgba, max_w=160, max_h=186)
        hh, hw, _ = head.shape
        hx = (self.vw - hw) // 2
        hy = max(6, (self.vh - 34 - hh) // 2 + 4)
        _alpha_blit(frame, head, hx, hy)

        # Optional minimal top-left status pill (toggle with 'h' hotkey)
        if show_hud:
            tag = "GOD" if god_mode else ("LIVE" if is_speaking else "IDLE")
            col = (255, 225, 90) if god_mode else ((110, 240, 110) if is_speaking else (120, 128, 145))
            draw_text(frame, 8, 8, tag, color=col, outline=(0, 0, 0), scale=1)

        # Single ASR word at a time in the bottom-right corner
        if show_text and current_word:
            word = current_word.strip()
            t_scale = 2 if len(word) <= 13 else 1
            tw, th = measure_text(word, scale=t_scale)
            tx = max(6, self.vw - 8 - tw)
            ty = self.vh - 8 - th
            draw_text(
                frame,
                tx,
                ty,
                word,
                color=(252, 232, 88),
                outline=(0, 0, 0),
                scale=t_scale,
            )

    def _compose_statusbar(
        self,
        frame: np.ndarray,
        face_rgba: np.ndarray,
        rms_norm: float,
        is_speaking: bool,
        visible_words: list[str],
        gasr_enabled: bool,
        show_text: bool,
    ) -> None:
        draw_text(frame, 12, 10, "DOOMCAM // UAC COMMS", color=(190, 60, 50))
        status = "TX LIVE" if is_speaking else "STANDBY"
        status_col = (120, 235, 110) if is_speaking else (130, 138, 150)
        draw_text(frame, 230, 10, status, color=status_col)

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

        head = _fit_sprite_nearest(face_rgba, max_w=76, max_h=92)
        hh, hw, _ = head.shape
        hx = 12 + (84 - hw) // 2
        hy = 72 + (100 - hh) // 2
        _alpha_blit(frame, head, hx, hy)

        draw_text(frame, 112, 78, "DOOMGUY:", color=(225, 92, 68))
        if not show_text:
            return
        lines = _wrap_words(visible_words, max_chars=31, max_lines=6)
        if not lines:
            draw_text(frame, 112, 95, "...", color=(90, 95, 110))
        else:
            for idx, line in enumerate(lines):
                col = (252, 232, 88) if idx == len(lines) - 1 else (235, 226, 185)
                draw_text(frame, 112, 94 + idx * 12, line, color=col)
