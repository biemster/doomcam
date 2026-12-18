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


def _auto_key_border_bg(rgba: np.ndarray, tolerance: int = 28) -> np.ndarray:
    """Flood-fill remove uniform background connected to frame corners."""
    h, w, _ = rgba.shape
    out = rgba.copy()
    corners = [out[0, 0], out[0, w - 1], out[h - 1, 0], out[h - 1, w - 1]]
    opaque_corners = [c[:3].astype(np.int16) for c in corners if c[3] > 200]
    if len(opaque_corners) < 3:
        return out

    ref = np.median(opaque_corners, axis=0)
    if np.max(np.linalg.norm(np.array(opaque_corners) - ref, axis=1)) > 24:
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


def quantize_to_8bit(
    img_rgba: Image.Image,
    pixel_w: int = 32,
    pixel_h: int = 40,
    palette_mode: str = "adaptive",
    colors: int = 32,
    dither: str = "bayer",
    key_bg: bool = True,
) -> np.ndarray:
    """Convert any portrait PIL image into a crisp quantized 8-bit RGBA array."""
    # Center-crop to target aspect ratio before pixelation
    iw, ih = img_rgba.size
    target_ratio = pixel_w / pixel_h
    cur_ratio = iw / ih
    if cur_ratio > target_ratio:
        new_w = int(round(ih * target_ratio))
        left = (iw - new_w) // 2
        img_rgba = img_rgba.crop((left, 0, left + new_w, ih))
    elif cur_ratio < target_ratio:
        new_h = int(round(iw / target_ratio))
        top = max(0, (ih - new_h) // 3)  # bias slightly upward toward face/head
        img_rgba = img_rgba.crop((0, top, iw, min(ih, top + new_h)))

    rgb_im = img_rgba.convert("RGB")
    rgb_im = ImageEnhance.Contrast(rgb_im).enhance(1.18)
    rgb_im = ImageEnhance.Color(rgb_im).enhance(1.12)
    small_rgb = rgb_im.resize((pixel_w, pixel_h), Image.Resampling.LANCZOS)
    small_a = img_rgba.split()[3].resize((pixel_w, pixel_h), Image.Resampling.NEAREST)

    rgb_arr = np.array(small_rgb, dtype=np.uint8)
    alpha_arr = np.array(small_a, dtype=np.uint8)

    if palette_mode == "adaptive":
        if dither == "bayer":
            bayer = np.tile(BAYER4, (pixel_h // 4 + 1, pixel_w // 4 + 1))[:pixel_h, :pixel_w, None]
            dithered = np.clip(rgb_arr.astype(np.float32) + bayer * 18.0, 0, 255).astype(np.uint8)
            q = Image.fromarray(dithered).quantize(
                colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
            )
        else:
            q = small_rgb.quantize(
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

    rgba = np.dstack([q_rgb, np.where(alpha_arr > 127, 255, 0).astype(np.uint8)])
    if key_bg:
        rgba = _auto_key_border_bg(rgba, tolerance=30)
    return rgba


def _detect_mouth_box(rgba: np.ndarray) -> tuple[int, int, int]:
    """Heuristically locate (mx_center, my_row, mouth_width) on an 8-bit portrait."""
    ys, xs = np.where(rgba[:, :, 3] > 20)
    if len(ys) == 0:
        h, w, _ = rgba.shape
        return w // 2, int(h * 0.72), max(4, w // 4)

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)

    sx0 = x0 + int(bw * 0.30)
    sx1 = x0 + int(bw * 0.70)
    sy0 = y0 + int(bh * 0.63)
    sy1 = min(y1 - 1, y0 + int(bh * 0.80))

    lum = (
        0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]
    ).astype(np.float32)

    best_y = sy0 + max(0, (sy1 - sy0) // 2)
    best_score = 1e9
    for y in range(max(1, sy0), max(2, sy1)):
        row_darkness = float(np.mean(lum[y, sx0 : sx1 + 1]))
        # Prefer dark horizontal lip crease bordered by brighter skin above/below
        contrast = float(np.mean(lum[max(0, y - 1), sx0 : sx1 + 1])) - row_darkness
        score = row_darkness - 0.65 * contrast
        if score < best_score:
            best_score = score
            best_y = y

    mx = (x0 + x1) // 2
    mw = max(4, int(round(bw * 0.28)))
    if mw % 2 == 1:
        mw += 1
    return mx, best_y, mw


def _apply_mouth_rig(
    base_rgba: np.ndarray,
    state: FaceState,
    mouth_box: tuple[int, int, int, int] | None,
    auto_eyes: bool = True,
) -> np.ndarray:
    """Apply procedural jaw-drop + LucasArts mouth visemes onto any 8-bit portrait."""
    h, w, _ = base_rgba.shape
    out = np.zeros((h + 1, w, 4), dtype=np.uint8)
    out[:h] = base_rgba

    if mouth_box is not None:
        mx0, my, mw, _mh = mouth_box
        mx = mx0 + mw // 2
    else:
        mx, my, mw = _detect_mouth_box(base_rgba)
        mx0 = max(1, mx - mw // 2)

    mx1 = min(w - 1, mx0 + mw)
    mouth = "round" if state.ouch else state.mouth
    jaw_drop = 1 if mouth in ("open", "wide", "round") else 0

    if jaw_drop and my + 1 < h:
        out[my + 2 : h + 1] = base_rgba[my + 1 : h]
        out[my + 1] = base_rgba[my]

    # Sample local skin & shadow colors near the mouth
    sample_y = max(0, my - 2)
    sample_x = max(0, mx0 - 1)
    skin_px = base_rgba[sample_y, sample_x]
    if skin_px[3] < 128:
        skin_px = np.array([196, 128, 92, 255], dtype=np.uint8)

    cavity = np.array([26, 10, 10, 255], dtype=np.uint8)
    teeth = np.array([228, 220, 208, 255], dtype=np.uint8)
    tongue = np.array([152, 58, 52, 255], dtype=np.uint8)
    lip_dark = np.clip(skin_px[:3].astype(np.int16) - 64, 18, 255).astype(np.uint8)
    lip_dark = np.array([*lip_dark, 255], dtype=np.uint8)

    if mouth == "slight" and my + 1 < h:
        out[my, mx0:mx1] = cavity
        if mx1 - mx0 >= 4:
            out[my, mx0 + 1 : mx1 - 1] = teeth
        out[my + 1, mx0:mx1] = lip_dark
    elif mouth == "open" and my + 2 < h + 1:
        out[my, mx0:mx1] = teeth
        out[my + 1, mx0:mx1] = cavity
        if mx1 - mx0 >= 4:
            out[my + 2, mx0 + 1 : mx1 - 1] = tongue
    elif mouth == "wide" and my + 2 < h + 1:
        wx0 = max(1, mx0 - 1)
        wx1 = min(w - 1, mx1 + 1)
        out[my, wx0:wx1] = teeth
        out[my + 1, wx0:wx1] = cavity
        out[my + 2, wx0:wx1] = cavity
        if wx1 - wx0 >= 4:
            out[my + 2, wx0 + 1 : wx1 - 1] = tongue
    elif mouth == "round" and my + 2 < h + 1:
        rx0 = max(1, mx - max(2, mw // 3))
        rx1 = min(w - 1, mx + max(2, mw // 3))
        out[my, rx0:rx1] = lip_dark
        out[my + 1, rx0:rx1] = cavity
        out[my + 2, rx0:rx1] = lip_dark
    elif mouth == "grin" and my + 1 < h:
        wx0 = max(1, mx0 - 1)
        wx1 = min(w - 1, mx1 + 1)
        out[my, wx0:wx1] = teeth
        out[my + 1, wx0:wx1] = lip_dark

    # Subtle eye effects for God mode / blink when enabled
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
                out[ey : ey + 2, lx0:lx1] = gold
                out[ey : ey + 2, rx0:rx1] = gold
            elif state.blink and not state.ouch:
                lid = np.clip(skin_px[:3].astype(np.int16) - 45, 20, 255).astype(np.uint8)
                lid = np.array([*lid, 255], dtype=np.uint8)
                out[ey, lx0:lx1] = lid
                out[ey, rx0:rx1] = lid

    return out


class SpritePortraitRenderer:
    """Renders animated GIF sprites or analyzed 8-bit portrait images."""

    def __init__(
        self,
        gif_path: str | None = None,
        portrait_image_path: str | None = None,
        pixel_size: tuple[int, int] = (32, 40),
        palette: str = "adaptive",
        colors: int = 32,
        dither: str = "bayer",
        mouth_box: tuple[int, int, int, int] | None = None,
        auto_eyes: bool = True,
        gif_rig: bool = True,
        key_bg: bool = True,
    ) -> None:
        self.mouth_box = mouth_box
        self.auto_eyes = auto_eyes
        self.gif_rig = gif_rig
        self.frames: list[np.ndarray] = []
        self.gaze_map: dict[int, int] = {}

        if gif_path:
            self._load_gif(gif_path, key_bg=key_bg)
        elif portrait_image_path:
            im = Image.open(portrait_image_path).convert("RGBA")
            arr = quantize_to_8bit(
                im,
                pixel_w=pixel_size[0],
                pixel_h=pixel_size[1],
                palette_mode=palette,
                colors=colors,
                dither=dither,
                key_bg=key_bg,
            )
            arr = _trim_rgba(arr)
            self.frames = [arr]
            self.gaze_map = {-1: 0, 0: 0, 1: 0}
        else:
            raise ValueError("Provide either gif_path or portrait_image_path")

    def _load_gif(self, path: str, key_bg: bool) -> None:
        im = Image.open(path)
        raw_frames: list[np.ndarray] = []
        for f in ImageSequence.Iterator(im):
            arr = np.array(f.convert("RGBA"), dtype=np.uint8)
            if key_bg:
                arr = _auto_key_border_bg(arr, tolerance=28)
            raw_frames.append(arr)

        # Compute union opaque bounding box across all GIF frames for stable alignment
        alpha_union = np.any([f[:, :, 3] > 20 for f in raw_frames], axis=0)
        ys, xs = np.where(alpha_union)
        if len(ys):
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            raw_frames = [f[y0:y1, x0:x1] for f in raw_frames]

        # Deduplicate consecutive identical frames
        dedup: list[np.ndarray] = []
        for f in raw_frames:
            if not dedup or not np.array_equal(f, dedup[-1]):
                dedup.append(f)
        self.frames = dedup or raw_frames

        # Map gaze (-1, 0, +1) heuristically across available GIF frames
        if len(self.frames) == 1:
            self.gaze_map = {-1: 0, 0: 0, 1: 0}
        elif len(self.frames) == 2:
            self.gaze_map = {-1: 0, 0: 0, 1: 1}
        else:
            # Estimate pupil horizontal centroid inside eye band (35%..52% height)
            scores: list[tuple[float, int]] = []
            h, w, _ = self.frames[0].shape
            ey0, ey1 = int(h * 0.35), max(int(h * 0.35) + 1, int(h * 0.52))
            xx = np.arange(w, dtype=np.float32)[None, :]
            for idx, f in enumerate(self.frames):
                band = f[ey0:ey1]
                lum = 0.299 * band[:, :, 0] + 0.587 * band[:, :, 1] + 0.114 * band[:, :, 2]
                darkness = np.where(band[:, :, 3] > 128, 255.0 - lum, 0.0)
                total = float(np.sum(darkness)) + 1e-5
                cx = float(np.sum(darkness * xx)) / total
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
    """Save an enlarged contact sheet of synthesized 8-bit states for quick inspection."""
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
    pad = 4
    cols = 4
    rows = 2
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
    p = argparse.ArgumentParser(description="Analyze a portrait photo into an 8-bit talking rig")
    p.add_argument("image", help="Input portrait PNG/JPG")
    p.add_argument("--out", default="rig_sheet.png", help="Output contact sheet PNG")
    p.add_argument("--pixel-size", default="32x40", help="Target 8-bit sprite size WxH")
    p.add_argument("--palette", default="doom", choices=("adaptive", "doom", "ega", "gameboy"))
    p.add_argument("--colors", type=int, default=32)
    p.add_argument("--dither", default="bayer", choices=("bayer", "floyd", "none"))
    args = p.parse_args()
    pw, ph = (int(v) for v in args.pixel_size.lower().split("x"))
    r = SpritePortraitRenderer(
        portrait_image_path=args.image,
        pixel_size=(pw, ph),
        palette=args.palette,
        colors=args.colors,
        dither=args.dither,
    )
    export_analysis_sheet(r, args.out)
    print(f"Saved 8-bit talking rig contact sheet to {args.out}")
