# DoomCam

A Linux virtual webcam (`v4l2loopback` + `ffmpeg`) that turns your microphone feed into an animated 8-bit talking head with LucasArts (*Indiana Jones and the Fate of Atlantis*) lip-sync and live word-by-word transcription powered by [`biemster/gasr`](https://github.com/biemster/gasr).

## Features

- **Selectable Layouts:**
  - `portrait` *(default, `576×720`)*: Centered 8-bit talking head with single-word real-time ASR output in the bottom-right corner.
  - `statusbar` *(`1280×720`)*: Classic Doom bottom status bar (`STBAR`) with mugshot bay, live VU telemetry, and rolling multi-line dialogue panel.
- **Three Portrait Backends:**
  1. **Procedural Doomguy** *(default)*: 2D curvature-lit `24×30` pixel marine with `st_stuff.c`-inspired idle eye glances, blinking, and jaw-dropping SCUMM mouth visemes.
  2. **Animated GIF Sprites** (`--sprites-gif`): Auto-keys uniform border backgrounds, strips export halo fringes, recovers chunky 8-bit pixel grids, tracks left/center/right gaze frames, and overlays talking mouth animation.
  3. **8-Bit Portrait Image Analyzer** (`--portrait-image`): Converts any portrait photo into a quantized 8-bit talking puppet (`adaptive`, `doom`, `ega`, or `gameboy` palettes with Bayer/Floyd dithering and automatic mouth/eye rigging).
- **Zero-Latency Lip-Sync + `gasr --words` Integration:** Tees raw 16 kHz PCM from `parec` for instant envelope-driven lip-sync while streaming directly into `gasr` (`--stdin --words --mode natcon --prior-w-pass1 0.26`).
- **Interactive Hotkeys, FIFO Control & Voice Triggers:** Trigger *God Mode*, *Evil Grin*, *Angry*, or *Ouch* from the terminal, Wayland/X11 shortcuts, or spoken keywords.

---

## Requirements

### System Packages
```bash
# Ubuntu / Debian
sudo apt install ffmpeg v4l2loopback-dkms v4l-utils pulseaudio-utils

# Arch Linux
sudo pacman -S ffmpeg v4l2loopback-dkms v4l-utils libpulse
```

### Python Dependencies
```bash
pip install numpy pillow
```

### `biemster/gasr` Setup
```bash
git clone https://github.com/biemster/gasr.git
cd gasr && make
pip install numpy marisa-trie
python3 tools/export_conch.py ./models
```

---

## Quick Start

### 1. Preview Locally (No Virtual Camera or `gasr` Required)
Tests microphone lip-sync and facial animation in an `ffplay` window:
```bash
python3 -m doomcam.main --preview
```

### 2. Create the Zoom-Compatible Virtual Webcam
`exclusive_caps=1` is required so Zoom, Chromium, and WebRTC detect the device as a camera:
```bash
sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="DoomCam" exclusive_caps=1
```

### 3. Go Live with `gasr --words`
By default, DoomCam invokes `gasr` with:
`--stdin --words --mode natcon --prior-w-pass1 0.26`
```bash
python3 -m doomcam.main \
  --device /dev/video10 \
  --gasr-bin /path/to/gasr/gasr \
  --gasr-models /path/to/gasr/models
```

In **Zoom** → *Settings → Video*:
- Select **DoomCam** as your camera.
- Uncheck **Mirror my video** (otherwise your own preview mirrors the subtitles).
- If your Zoom client insists on 16:9 negotiation instead of `576×720`, add `--pad-landscape`.

---

## Common Usage Examples

### Classic Doom Status Bar Layout
```bash
python3 -m doomcam.main --layout statusbar --preview
```

### Animated Doomguy GIF (with 8-Bit Pixel Recovery & Lip-Sync)
```bash
python3 -m doomcam.main --sprites-gif doomguy.gif --preview
```
*(Optional: pass `--no-gif-pixelate` to keep high-res GIF frames, or `--no-gif-rig` to skip mouth overlay.)*

### Convert Any Portrait Photo into an 8-Bit Puppet
Inspect the quantized 8-bit rig contact sheet first:
```bash
python3 -m doomcam.portrait_rig portrait.jpg --palette doom --dither bayer --out rig_sheet.png
```
Run live with that portrait:
```bash
python3 -m doomcam.main \
  --portrait-image portrait.jpg \
  --palette doom \
  --dither bayer \
  --pixel-size 32x40 \
  --preview
```
If the auto-detected mouth sits slightly off on a stylized portrait, adjust it explicitly in sprite pixel coordinates with `--mouth-box x,y,w,h`.

### Custom `gasr` Flags (e.g., Speaker Isolation or Legacy JSONL)
Extra flags merge cleanly on top of the defaults (or use `--no-default-gasr-flags` for full verbatim control):
```bash
# Add speaker isolation on top of --words defaults
python3 -m doomcam.main \
  --device /dev/video10 \
  --gasr-bin /path/to/gasr \
  --gasr-models /path/to/models \
  --gasr-flags "--speaker-db /path/to/voices.db --voice-match 0.65"

# Use legacy JSONL streaming mode instead of --words
python3 -m doomcam.main \
  --gasr-bin /path/to/gasr \
  --gasr-models /path/to/models \
  --gasr-format jsonl \
  --layout statusbar \
  --preview
```

---

## Hotkeys, FIFO Control & Voice Triggers

### Terminal Hotkeys
When running interactively in a terminal:
| Key | Action |
|---|---|
| `g` | Toggle **God Mode** (golden glowing eyes) |
| `e` | Trigger **Evil Grin** |
| `a` | Toggle **Angry / Rampage** brow |
| `o` | Trigger **Ouch / Shock** expression |
| `1` / `2` / `3` / `0` | Gaze Left / Center / Right / Auto |
| `t` | Toggle ASR subtitle text visibility |
| `h` | Toggle mini status HUD (`portrait` layout) |
| `c` | Clear current transcript text |
| `q` | Quit |

### Desktop Shortcut Control (X11 & Wayland)
Start DoomCam with a named pipe:
```bash
python3 -m doomcam.main --control-fifo /tmp/doomcam.ctl --device /dev/video10
```
Bind any desktop shortcut to send commands while Zoom has focus:
```bash
echo god > /tmp/doomcam.ctl     # god_on | god_off | toggle_god | grin | angry | ouch | clear
```

### Built-in Voice Triggers
Automatically triggered from live ASR words (disable with `--no-voice-triggers` or supply custom regex rules via `--voice-triggers rules.json`):
- `"iddqd"`, `"god mode"`, `"activate god"` → Enable God Mode
- `"mortal"`, `"disable god"` → Disable God Mode
- `"rip and tear"`, `"hell yeah"`, `"awesome"`, `"nailed it"` → Evil Grin
- `"whoa"`, `"oh no"`, `"what the"`, `"ouch"` → Shock / Ouch
- `"angry"`, `"unbelievable"`, `"broken"`, `"damn"` → Angry brow
- `"clear screen"`, `"clear text"` → Clear transcript

Custom `rules.json` format:
```json
[
  {"pattern": "\\bdeploy\\b", "action": "ouch"},
  {"pattern": "\\bship it\\b", "action": "grin"}
]
```

---

## Project Structure

```text
doomcam/
├── __init__.py       # Package exports
├── main.py           # CLI, hotkey/FIFO loop, ffmpeg/ffplay output
├── doom_face.py      # Procedural Doomguy generator & expression/trigger engine
├── portrait_rig.py   # GIF loader, 8-bit image quantizer & mouth/eye rigging
├── audio_asr.py      # parec PCM tee, vocal RMS envelope & biemster/gasr client
├── compositor.py     # 'portrait' & 'statusbar' retro canvas compositors
└── pixel_font.py     # Built-in 5x7 bitmap pixel font renderer
```
