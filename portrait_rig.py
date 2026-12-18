from __future__ import annotations
import argparse
from collections import deque
import numpy as np
from PIL import Image, ImageEnhance, ImageSequence
from .doom_face import FaceState

# Subset of classic Doom PLAYPAL RGB colors for "doom" palette quantization
DOOM_PALETTE_RGB = [
    (0, 0, 0), (31, 23, 11), (55, 39, 19), (79, 55, 27), (107, 71, 39), (139, 95, 51),
    (167, 115, 67), (195, 139, 87), (219, 167, 115), (239, 195, 151), (255, 223, 187),
    (71, 31, 19), (103, 47, 31), (135, 67, 43), (167, 91, 59), (199, 119, 83),
    (223, 147, 111), (243, 179, 143), (255, 211, 179),
    (39, 39, 39), (67, 67, 67), (99, 99, 99), (131, 131, 131), (167, 167, 167),
    (203, 203, 203), (239, 239, 239),
    (79, 0, 0), (135, 0, 0), (191, 0, 0), (247, 0, 0),
    (31, 63, 23), (55, 95, 39), (83, 131, 55), (115, 167, 79),
    (27, 43, 95), (51, 79, 143), (87, 123, 195), (135, 175, 239),
    (155, 111, 19), (207, 159, 31), (255, 215, 67),
]

EGA_PALETTE_RGB = [
    (0, 0, 0), (0, 0, 170), (0, 170, 0), (0, 170, 170),
    (170, 0, 0), (170, 0, 170), (170, 85, 0), (170, 170, 170),
    (85, 85, 85), (85, 85, 255), (85, 255, 85), (85, 255, 255),
    (255, 85, 85), (255, 85, 255), (255, 255, 85), (255, 255, 255),
]

GAMEBOY_PALETTE_RGB = [
    (15, 56, 15), (48, 98, 48), (139, 172, 15), (155, 188, 15),
]

BAYER4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


def _auto_key_border_bg(rgba: np.ndarray, tolerance: int = 36) -> np.ndarray:
    """Flood-fill remove uniform background connected to frame corners."""
    h, w, _ = rgba.shape
    out = rgba.copy()
    corners = [out[0, 0], out[0, w - 1], out[h - 1, 0], out[h - 1, w - 1]]
    opaque_corners = [c[:3].astype(np.int16) for c in corners if c[3] > 200]
    if len(opaque_corners) < 3:
        return out

    ref = np.median(opaque_corners, axis=0)
    if np.max(np.linalg.norm(np.array(opaque_corners) - ref, axis=1)) > 28:
        return out

    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for sx in range(w):
        q.append((0, sx))
        q.append((h - 1, sx))
    for sy in range(h):
        q.append((sy, 0))
        q.append((sy, w - 1))

    tol_sq = float(tolerance * tolerance)
    rgb = out[:, :, :3].astype(np.float32)
    while q:
        y, x = q.popleft()
        if y < 0 or y >= h or x < 0 or x >= w or visited[y, x]:
            continue
        visited[y, x] = True
        if out[y, x, 3] <= 20:
            continue
        diff = rgb[y, x] - ref
        if float(np.dot(diff, diff)) <= tol_sq:
            out[y, x, 3] = 0
            q.extend(((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)))
    return out


def _clean_border_halo(rgba: np.ndarray, passes: int = 3) -> np.ndarray:
    """Strip anti-aliased white fringes and red/maroon export outlines touching alpha=0."""
    out = rgba.copy()
    for _ in range(passes):
        opaque = out[:, :, 3] > 20
        pad = np.pad(opaque, 1, constant_values=False)
        edge = opaque & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
        if not np.any(edge):
            break

        r = out[:, :, 0].astype(np.int16)
        g = out[:, :, 1].astype(np.int16)
        b = out[:, :, 2].astype(np.int16)

        white_fringe = (np.minimum(np.minimum(r, g), b) > 155) | ((r + g + b) > 570)
        red_halo = (r > 42) & ((r - np.maximum(g, b)) > 30) & (r > 2.1 * np.maximum(g, 1)) & (r > 2.1 * np.maximum(b, 1))
        out[edge & (white_fringe | red_halo), 3] = 0
    return out


def _downsample_pixel_art(rgba: np.ndarray, tw: int, th: int) -> np.ndarray:
    """
    Downsample pre-upscaled pixel-art frames to a true 8-bit grid via cell-wise
    opaque median sampling (preserves hard pixel edges without blurring or halo bleed).
    """
    sh, sw, _ = rgba.shape
    out = np.zeros((th, tw, 4), dtype=np.uint8)
    for ty in range(th):
        y0 = int(ty * sh / th)
        y1 = max(y0 + 1, int((ty + 1) * sh / th))
        for tx in range(tw):
            x0 = int(tx * sw / tw)
            x1 = max(x0 + 1, int((tx + 1) * sw / tw))
            cell = rgba[y0:y1, x0:x1]
            opaque = cell[:, :, 3] > 128
            if float(np.mean(opaque)) < 0.45:
                continue
            pts = cell[opaque][:, :3]
            med = np.median(pts, axis=0).astype(np.uint8)
            out[ty, tx] = (med[0], med[1], med[2], 255)
    return out


def _trim_rgba(rgba: np.ndarray) -> np.ndarray:
    ys, xs = np.where(rgba[:, :, 3] > 20)
    if len(ys) == 0:
        return rgba
    return rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _quantize_fixed_palette(
    rgb: np.ndarray, palette: list[tuple[int, int, int]], dither: str
) -> np.ndarray:
    h, w, _ = rgb.shape
    pal = np.array(palette, dtype=np.float32)
    work = rgb.astype(np.float32)
    if dither == "bayer":
        bayer = np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w, None]
        work = np.clip(work + bayer * 36.0, 0.0, 255.0)
        flat = work.reshape(-1, 3)
        dists = np.sum((flat[:, None, :] - pal[None, :, :]) ** 2, axis=2)
        idx = np.argmin(dists, axis=1)
        return pal[idx].reshape(h, w, 3).astype(np.uint8)
    elif dither == "floyd":
        out = np.zeros_like(rgb)
        for y in range(h):
            for x in range(w):
                old = np.clip(work[y, x], 0.0, 255.0)
                idx = int(np.argmin(np.sum((pal - old) ** 2, axis=1)))
                new = pal[idx]
                out[y, x] = new.astype(np.uint8)
                err = old - new
                if x + 1 < w:
                    work[y, x + 1] += err * (7 / 16)
                if y + 1 < h:
                    if x > 0:
                        work[y + 1, x - 1] += err * (3 / 16)
                    work[y + 1, x] += err * (5 / 16)
                    if x + 1 < w:
                        work[y + 1, x + 1] += err * (1 / 16)
        return out
    else:
        flat = work.reshape(-1, 3)
        dists = np.sum((flat[:, None, :] - pal[None, :, :]) ** 2, axis=2)
        idx = np.argmin(dists, axis=1)
        return pal[idx].reshape(h, w, 3).astype(np.uint8)


def _apply_palette_rgba(
    rgba: np.ndarray, palette_mode: str, colors: int, dither: str
) -> np.ndarray:
    h, w, _ = rgba.shape
    rgb_arr = rgba[:, :, :3]
    alpha_arr = rgba[:, :, 3]

    if palette_mode == "adaptive":
        if dither == "bayer":
            bayer = np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w, None]
            dithered = np.clip(rgb_arr.astype(np.float32) + bayer * 18.0, 0, 255).astype(np.uint8)
            q = Image.fromarray(dithered).quantize(
                colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
            )
        else:
            q = Image.fromarray(rgb_arr).quantize(
                colors=colors,
                method=Image.Quantize.MEDIANCUT,
                dither=Image.Dither.FLOYDSTEINBERG if dither == "floyd" else Image.Dither.NONE,
            )
        q_rgb = np.array(q.convert("RGB"), dtype=np.uint8)
    elif palette_mode == "doom":
        q_rgb = _quantize_fixed_palette(rgb_arr, DOOM_PALETTE_RGB, dither)
    elif palette_mode == "ega":
        q_rgb = _quantize_fixed_palette(rgb_arr, EGA_PALETTE_RGB, dither)
    elif palette_mode == "gameboy":
        q_rgb = _quantize_fixed_palette(rgb_arr, GAMEBOY_PALETTE_RGB, dither)
    else:
        raise ValueError(f"Unknown palette_mode: {palette_mode}")

    return np.dstack([q_rgb, alpha_arr])


def quantize_to_8bit(
    img_rgba: Image.Image,
    pixel_w: int = 32,
    pixel_h: int = 40,
    palette_mode: str = "adaptive",
    colors: int = 32,
    dither: str = "bayer",
    key_bg: bool = True,
) -> np.ndarray:
    iw, ih = img_rgba.size
    target_ratio = pixel_w / pixel_h
    cur_ratio = iw / ih
    if cur_ratio > target_ratio:
        new_w = int(round(ih * target_ratio))
        left = (iw - new_w) // 2
        img_rgba = img_rgba.crop((left, 0, left + new_w, ih))
    elif cur_ratio < target_ratio:
        new_h = int(round(iw / target_ratio))
        top = max(0, (ih - new_h) // 3)
        img_rgba = img_rgba.crop((0, top, iw, min(ih, top + new_h)))

    rgb_im = ImageEnhance.Color(ImageEnhance.Contrast(img_rgba.convert("RGB")).enhance(1.18)).enhance(1.12)
    small_rgb = rgb_im.resize((pixel_w, pixel_h), Image.Resampling.LANCZOS)
    small_a = img_rgba.split()[3].resize((pixel_w, pixel_h), Image.Resampling.NEAREST)

    raw_rgba = np.dstack([
        np.array(small_rgb, dtype=np.uint8),
        np.where(np.array(small_a, dtype=np.uint8) > 127, 255, 0).astype(np.uint8),
    ])
    rgba = _apply_palette_rgba(raw_rgba, palette_mode, colors, dither)
    if key_bg:
        rgba = _auto_key_border_bg(rgba, tolerance=30)
    return rgba


def _detect_mouth_box(rgba: np.ndarray) -> tuple[int, int, int]:
    """Locate (mx_center, my_row, mouth_width) below the nose shadow."""
    ys, xs = np.where(rgba[:, :, 3] > 20)
    if len(ys) == 0:
        h, w, _ = rgba.shape
        return w // 2, int(h * 0.75), max(6, int(w * 0.34))

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)

    sx0 = x0 + int(bw * 0.28)
    sx1 = x0 + int(bw * 0.72)
    sy0 = y0 + int(bh * 0.68)  # cleanly below Doomguy's nose tip shadow
    sy1 = min(y1 - 1, y0 + int(bh * 0.84))
    target_y = y0 + bh * 0.75

    lum = (
        0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]
    ).astype(np.float32)

    best_y = int(round(target_y))
    best_score = 1e9
    for y in range(max(1, sy0), max(2, sy1)):
        row_dark = float(np.mean(lum[y, sx0 : sx1 + 1]))
        contrast = float(np.mean(lum[max(0, y - 1), sx0 : sx1 + 1])) - row_dark
        center_penalty = abs(y - target_y) * 4.5
        score = row_dark - 0.60 * contrast + center_penalty
        if score < best_score:
            best_score = score
            best_y = y

    mx = (x0 + x1) // 2
    mw = max(6, int(round(bw * 0.34)))
    if mw % 2 == 1:
        mw += 1
    return mx, best_y, mw


def _apply_mouth_rig(
    base_rgba: np.ndarray,
    state: FaceState,
    mouth_box: tuple[int, int, int, int] | None,
    auto_eyes: bool = True,
) -> np.ndarray:
    """Apply pronounced LucasArts SCUMM talking mouth + proportional jaw drop."""
    h, w, _ = base_rgba.shape
    unit = max(1, int(round(h / 30.0)))
    drop_px = unit if ("open" in state.mouth or state.mouth in ("wide", "round") or state.ouch) else 0

    out = np.zeros((h + unit, w, 4), dtype=np.uint8)
    out[:h] = base_rgba

    if mouth_box is not None:
        mx0, my, mw, _mh = mouth_box
        mx = mx0 + mw // 2
    else:
        mx, my, mw = _detect_mouth_box(base_rgba)
        mx0 = max(1, mx - mw // 2)

    mx1 = min(w - 1, mx0 + mw)
    mouth = "round" if state.ouch else state.mouth

    if drop_px and my + unit < h:
        out[my + 2 * unit : h + unit] = base_rgba[my + unit : h]
        for k in range(unit):
            if my + unit + k < h + unit:
                out[my + unit + k] = base_rgba[my]

    sample_y = max(0, my - 2 * unit)
    sample_x = max(0, mx0 - unit)
    skin_px = base_rgba[sample_y, sample_x]
    if skin_px[3] < 128:
        skin_px = np.array([196, 128, 92, 255], dtype=np.uint8)

    cavity = np.array([22, 8, 8, 255], dtype=np.uint8)
    teeth = np.array([220, 210, 196, 255], dtype=np.uint8)
    tongue = np.array([145, 52, 46, 255], dtype=np.uint8)
    lip_dark = np.clip(skin_px[:3].astype(np.int16) - 66, 16, 255).astype(np.uint8)
    lip_dark = np.array([*lip_dark, 255], dtype=np.uint8)

    def _fill(y0: int, y1: int, x0: int, x1: int, col: np.ndarray) -> None:
        yc0, yc1 = max(0, y0), min(h + unit, y1)
        xc0, xc1 = max(0, x0), min(w, x1)
        if yc0 < yc1 and xc0 < xc1:
            out[yc0:yc1, xc0:xc1] = col

    if mouth == "slight":
        # Distinct dark parted mouth + lower lip shadow (no bright white stripe)
        _fill(my, my + unit, mx0, mx1, cavity)
        _fill(my + unit, my + 2 * unit, mx0 + unit, mx1 - unit, lip_dark)
    elif mouth == "open":
        _fill(my, my + unit, mx0, mx1, cavity)
        _fill(my, my + unit, mx0 + unit, mx1 - unit, teeth)
        _fill(my + unit, my + 2 * unit, mx0, mx1, cavity)
        _fill(my + 2 * unit, my + 3 * unit, mx0, mx1, cavity)
        _fill(my + 2 * unit, my + 3 * unit, mx0 + unit, mx1 - unit, tongue)
    elif mouth == "wide":
        wx0 = max(1, mx0 - unit)
        wx1 = min(w - 1, mx1 + unit)
        _fill(my, my + unit, wx0, wx1, cavity)
        _fill(my, my + unit, wx0 + unit, wx1 - unit, teeth)
        _fill(my + unit, my + 3 * unit, wx0, wx1, cavity)
        _fill(my + 2 * unit, my + 3 * unit, wx0 + 2 * unit, wx1 - 2 * unit, tongue)
        _fill(my + 3 * unit, my + 4 * unit, wx0 + unit, wx1 - unit, lip_dark)
    elif mouth == "round":
        rx0 = max(1, mx - max(2 * unit, mw // 3))
        rx1 = min(w - 1, mx + max(2 * unit, mw // 3))
        _fill(my, my + unit, rx0, rx1, lip_dark)
        _fill(my + unit, my + 3 * unit, rx0, rx1, cavity)
        _fill(my + 3 * unit, my + 4 * unit, rx0, rx1, lip_dark)
    elif mouth == "grin":
        wx0 = max(1, mx0 - unit)
        wx1 = min(w - 1, mx1 + unit)
        _fill(my, my + unit, wx0, wx1, lip_dark)
        _fill(my, my + unit, wx0 + unit, wx1 - unit, teeth)
        _fill(my + unit, my + 2 * unit, wx0 + unit, wx1 - unit, lip_dark)

    if auto_eyes:
        ys, xs = np.where(base_rgba[:, :, 3] > 20)
        if len(ys):
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            ey = y0 + int((y1 - y0) * 0.44)
            bw = x1 - x0 + 1
            lx0, lx1 = x0 + int(bw * 0.22), x0 + int(bw * 0.40)
            rx0, rx1 = x0 + int(bw * 0.60), x0 + int(bw * 0.78)
            if state.god_mode:
                gold = np.array([255, 240, 110, 255], dtype=np.uint8)
                _fill(ey, ey + max(1, round(h / 20)), lx0, lx1, gold)
                _fill(ey, ey + max(1, round(h / 20)), rx0, rx1, gold)
            elif state.blink and not state.ouch:
                lid = np.clip(skin_px[:3].astype(np.int16) - 45, 20, 255).astype(np.uint8)
                lid = np.array([*lid, 255], dtype=np.uint8)
                _fill(ey, ey + unit, lx0, lx1, lid)
                _fill(ey, ey + unit, rx0, rx1, lid)

    return out


class SpritePortraitRenderer:
    """Renders animated GIF sprites (with 8-bit grid recovery) or analyzed 8-bit photos."""

    def __init__(
        self,
        gif_path: str | None = None,
        portrait_image_path: str | None = None,
        pixel_size: tuple[int, int] | None = None,
        palette: str | None = None,
        colors: int = 32,
        dither: str = "none",
        mouth_box: tuple[int, int, int, int] | None = None,
        auto_eyes: bool = True,
        gif_rig: bool = True,
        gif_pixelate: bool = True,
        key_bg: bool = True,
    ) -> None:
        self.mouth_box = mouth_box
        self.auto_eyes = auto_eyes
        self.gif_rig = gif_rig
        self.frames: list[np.ndarray] = []
        self.gaze_map: dict[int, int] = {}

        if gif_path:
            self._load_gif(
                gif_path,
                pixel_size=pixel_size,
                palette=palette,
                colors=colors,
                dither=dither,
                gif_pixelate=gif_pixelate,
                key_bg=key_bg,
            )
        elif portrait_image_path:
            pw, ph = pixel_size if pixel_size else (32, 40)
            im = Image.open(portrait_image_path).convert("RGBA")
            arr = quantize_to_8bit(
                im,
                pixel_w=pw,
                pixel_h=ph,
                palette_mode=palette or "adaptive",
                colors=colors,
                dither=dither if dither else "bayer",
                key_bg=key_bg,
            )
            self.frames = [_trim_rgba(arr)]
            self.gaze_map = {-1: 0, 0: 0, 1: 0}
        else:
            raise ValueError("Provide either gif_path or portrait_image_path")

    def _load_gif(
        self,
        path: str,
        pixel_size: tuple[int, int] | None,
        palette: str | None,
        colors: int,
        dither: str,
        gif_pixelate: bool,
        key_bg: bool,
    ) -> None:
        im = Image.open(path)
        raw_frames: list[np.ndarray] = []
        for f in ImageSequence.Iterator(im):
            arr = np.array(f.convert("RGBA"), dtype=np.uint8)
            if key_bg:
                arr = _auto_key_border_bg(arr, tolerance=36)
                arr = _clean_border_halo(arr, passes=3)
            raw_frames.append(arr)

        alpha_union = np.any([f[:, :, 3] > 20 for f in raw_frames], axis=0)
        ys, xs = np.where(alpha_union)
        if len(ys):
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            raw_frames = [f[y0:y1, x0:x1] for f in raw_frames]

        # Recover true chunky 8-bit pixel grid for pre-upscaled web GIFs
        fh, fw, _ = raw_frames[0].shape
        if gif_pixelate and (pixel_size is not None or fh > 48 or fw > 48):
            if pixel_size is not None:
                tw, th = pixel_size
            else:
                th = 30
                tw = max(16, int(round(th * fw / fh)))
            raw_frames = [_downsample_pixel_art(f, tw, th) for f in raw_frames]

        if palette is not None:
            raw_frames = [_apply_palette_rgba(f, palette, colors, dither) for f in raw_frames]

        dedup: list[np.ndarray] = []
        for f in raw_frames:
            if not dedup or not np.array_equal(f, dedup[-1]):
                dedup.append(f)
        self.frames = dedup or raw_frames

        if len(self.frames) == 1:
            self.gaze_map = {-1: 0, 0: 0, 1: 0}
        elif len(self.frames) == 2:
            self.gaze_map = {-1: 0, 0: 0, 1: 1}
        else:
            scores: list[tuple[float, int]] = []
            h, w, _ = self.frames[0].shape
            ey0, ey1 = int(h * 0.35), max(int(h * 0.35) + 1, int(h * 0.52))
            xx = np.arange(w, dtype=np.float32)[None, :]
            for idx, f in enumerate(self.frames):
                band = f[ey0:ey1]
                lum = 0.299 * band[:, :, 0] + 0.587 * band[:, :, 1] + 0.114 * band[:, :, 2]
                darkness = np.where(band[:, :, 3] > 128, 255.0 - lum, 0.0)
                cx = float(np.sum(darkness * xx)) / (float(np.sum(darkness)) + 1e-5)
                scores.append((cx, idx))
            scores.sort()
            self.gaze_map = {
                -1: scores[0][1],
                0: scores[len(scores) // 2][1],
                1: scores[-1][1],
            }

    def render(self, state: FaceState) -> np.ndarray:
        idx = self.gaze_map.get(state.gaze, 0)
        base = self.frames[idx]
        if self.gif_rig:
            return _apply_mouth_rig(base, state, self.mouth_box, auto_eyes=self.auto_eyes)
        return base


def export_analysis_sheet(renderer: SpritePortraitRenderer, out_path: str) -> None:
    states = [
        ("closed", FaceState(mouth="closed")),
        ("slight", FaceState(mouth="slight")),
        ("open", FaceState(mouth="open")),
        ("wide", FaceState(mouth="wide")),
        ("round", FaceState(mouth="round")),
        ("grin", FaceState(mouth="grin")),
        ("blink", FaceState(blink=True)),
        ("god", FaceState(god_mode=True)),
    ]
    tiles = [renderer.render(st) for _, st in states]
    th, tw, _ = tiles[0].shape
    pad, cols, rows = 4, 4, 2
    sheet = np.zeros((rows * (th + pad) + pad, cols * (tw + pad) + pad, 4), dtype=np.uint8)
    sheet[:, :] = (22, 24, 30, 255)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        y = pad + r * (th + pad)
        x = pad + c * (tw + pad)
        alpha = tile[:, :, 3] > 0
        sheet[y : y + th, x : x + tw][alpha] = tile[alpha]

    Image.fromarray(sheet).resize(
        (sheet.shape[1] * 4, sheet.shape[0] * 4), Image.Resampling.NEAREST
    ).save(out_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Analyze a portrait photo/GIF into an 8-bit talking rig")
    p.add_argument("image", help="Input portrait PNG/JPG/GIF")
    p.add_argument("--out", default="rig_sheet.png", help="Output contact sheet PNG")
    p.add_argument("--pixel-size", default=None, help="Target 8-bit sprite size WxH")
    p.add_argument("--palette", default="doom", choices=("adaptive", "doom", "ega", "gameboy"))
    p.add_argument("--colors", type=int, default=32)
    p.add_argument("--dither", default="bayer", choices=("bayer", "floyd", "none"))
    args = p.parse_args()
    psize = tuple(int(v) for v in args.pixel_size.lower().split("x")) if args.pixel_size else None
    is_gif = args.image.lower().endswith(".gif")
    r = SpritePortraitRenderer(
        gif_path=args.image if is_gif else None,
        portrait_image_path=None if is_gif else args.image,
        pixel_size=psize,
        palette=args.palette if not is_gif else None,
        colors=args.colors,
        dither=args.dither,
    )
    export_analysis_sheet(r, args.out)
    print(f"Saved 8-bit talking rig contact sheet to {args.out}")
