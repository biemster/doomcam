from __future__ import annotations
import argparse
import os
import select
import signal
import stat
import subprocess
import sys
import termios
import time
import tty
from .audio_asr import AudioAndGasrPipeline
from .compositor import FrameCompositor
from .doom_face import DoomFaceAnimator, ProceduralDoomFace, VoiceTriggerEngine
from .portrait_rig import SpritePortraitRenderer, export_analysis_sheet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DoomCam: Procedural/8-bit Talking Head + gasr Virtual Webcam")

    # Layout & video sink
    p.add_argument("--layout", default="portrait", choices=("portrait", "statusbar"), help="Default: portrait talking head")
    p.add_argument("--scale", type=int, default=None, help="Integer upscale factor (default: 3 for portrait => 576x720, 4 for statusbar => 1280x720)")
    p.add_argument("--pad-landscape", action="store_true", help="Pad portrait layout inside 16:9 black bars if Zoom refuses portrait dimensions")
    p.add_argument("--device", default="/dev/video10", help="v4l2loopback device path")
    p.add_argument("--fps", type=int, default=30, help="Output framerate")
    p.add_argument("--pix-fmt", default="yuv420p", help="v4l2 output pixel format (yuv420p or yuyv422)")
    p.add_argument("--preview", action="store_true", help="Open local ffplay preview window")

    # Portrait source & 8-bit analysis mode
    p.add_argument("--sprites-gif", default=None, help="Animated GIF sprite path (auto-keys background + adds lip-sync)")
    p.add_argument("--no-gif-rig", action="store_true", help="Play GIF frames without synthesizing overlay mouth movement")
    p.add_argument("--no-gif-pixelate", action="store_true", help="Keep original GIF resolution instead of downsampling to 8-bit grid")
    p.add_argument("--portrait-image", default=None, help="Portrait photo path to convert into an 8-bit talking rig")
    p.add_argument("--pixel-size", default=None, help="Target 8-bit size WxH (default: ~25x30 for oversized GIFs, 32x40 for photos)")
    p.add_argument("--palette", default=None, choices=("adaptive", "doom", "ega", "gameboy"))
    p.add_argument("--colors", type=int, default=32, help="Color count for adaptive palette quantization")
    p.add_argument("--dither", default="bayer", choices=("bayer", "floyd", "none"))
    p.add_argument("--mouth-box", default=None, help="Manual mouth rect x,y,w,h in sprite pixel coords")
    p.add_argument("--no-auto-eyes", action="store_true", help="Disable blink/god-mode eye overlay on GIF/image portraits")
    p.add_argument("--no-key-bg", action="store_true", help="Keep border background pixels instead of auto-keying")
    p.add_argument("--export-rig", default=None, help="Save 8-bit analysis contact sheet PNG to path and exit")

    # Audio & gasr options
    p.add_argument("--mic", default=None, help="PulseAudio/PipeWire source name for parec -d")
    p.add_argument("--gasr-bin", default=None, help="Path to compiled biemster/gasr binary")
    p.add_argument("--gasr-models", default=None, help="Path to gasr models dir")
    p.add_argument("--gasr-flags", default=None, help="Extra/override flags passed to gasr (quoted string)")
    p.add_argument("--no-default-gasr-flags", action="store_true", help="Pass only --gasr-flags verbatim")
    p.add_argument("--gasr-format", default="auto", choices=("auto", "words", "word-line", "jsonl"), help="ASR output format (default: auto / --words 1 word per line)")
    p.add_argument("--fade-seconds", type=float, default=None, help="Silence timeout before clearing text")

    # Triggers & hotkeys
    p.add_argument("--no-voice-triggers", action="store_true", help="Disable automatic ASR keyword triggers")
    p.add_argument("--voice-triggers", default=None, help="Path to JSON array of {pattern, action} voice triggers")
    p.add_argument("--control-fifo", default=None, help="Optional FIFO path for external hotkey commands (e.g. echo god > fifo)")
    return p.parse_args()


def _parse_mouth_box(val: str | None) -> tuple[int, int, int, int] | None:
    if not val:
        return None
    parts = [int(x.strip()) for x in val.split(",")]
    if len(parts) != 4:
        raise ValueError("--mouth-box must be x,y,w,h")
    return parts[0], parts[1], parts[2], parts[3]


def _setup_fifo(path: str | None) -> int | None:
    if not path:
        return None
    if os.path.exists(path):
        if not stat.S_ISFIFO(os.stat(path).st_mode):
            raise RuntimeError(f"{path} exists and is not a FIFO")
    else:
        os.mkfifo(path)
    return os.open(path, os.O_RDONLY | os.O_NONBLOCK)


def main() -> int:
    args = parse_args()
    mouth_box = _parse_mouth_box(args.mouth_box)
    pixel_size = (
        tuple(int(v) for v in args.pixel_size.lower().split("x"))
        if args.pixel_size
        else None
    )

    if args.sprites_gif or args.portrait_image:
        face_gen: ProceduralDoomFace | SpritePortraitRenderer = SpritePortraitRenderer(
            gif_path=args.sprites_gif,
            portrait_image_path=args.portrait_image,
            pixel_size=pixel_size,
            palette=args.palette,
            colors=args.colors,
            dither=args.dither if args.portrait_image else "none",
            mouth_box=mouth_box,
            auto_eyes=not args.no_auto_eyes,
            gif_rig=not args.no_gif_rig,
            gif_pixelate=not args.no_gif_pixelate,
            key_bg=not args.no_key_bg,
        )
        if args.export_rig and isinstance(face_gen, SpritePortraitRenderer):
            export_analysis_sheet(face_gen, args.export_rig)
            print(f"Exported 8-bit rig sheet to {args.export_rig}")
            return 0
    else:
        face_gen = ProceduralDoomFace()

    compositor = FrameCompositor(
        layout=args.layout,
        scale=args.scale,
        pad_landscape=args.pad_landscape,
    )

    if args.preview:
        sink_cmd = [
            "ffplay", "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{compositor.out_w}x{compositor.out_h}",
            "-framerate", str(args.fps), "-window_title", "DoomCam Preview", "-i", "-",
        ]
    else:
        sink_cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{compositor.out_w}x{compositor.out_h}",
            "-r", str(args.fps), "-i", "-",
            "-f", "v4l2", "-pix_fmt", args.pix_fmt, args.device,
        ]

    fade_s = args.fade_seconds if args.fade_seconds is not None else (2.4 if args.layout == "portrait" else 4.5)
    sink_proc = subprocess.Popen(sink_cmd, stdin=subprocess.PIPE)
    pipeline = AudioAndGasrPipeline(
        gasr_bin=args.gasr_bin,
        gasr_models=args.gasr_models,
        mic_device=args.mic,
        gasr_flags=args.gasr_flags,
        replace_gasr_flags=args.no_default_gasr_flags,
        gasr_format=args.gasr_format,
        fade_seconds=fade_s,
    )
    pipeline.start()

    animator = DoomFaceAnimator()
    triggers = VoiceTriggerEngine(
        rules_path=args.voice_triggers,
        enabled=not args.no_voice_triggers,
    )

    show_text = True
    show_hud = False
    running = True

    def _apply_command(cmd: str) -> None:
        nonlocal show_text, show_hud, running
        c = cmd.strip().lower()
        if c in ("g", "god", "toggle_god"):
            animator.trigger("toggle_god")
        elif c == "god_on":
            animator.trigger("god_on")
        elif c == "god_off":
            animator.trigger("god_off")
        elif c in ("e", "grin"):
            animator.trigger("grin")
        elif c in ("a", "angry"):
            animator.trigger("toggle_angry")
        elif c in ("o", "ouch"):
            animator.trigger("ouch")
        elif c in ("c", "clear", "clear_text"):
            pipeline.clear_transcript()
        elif c in ("t", "toggle_text"):
            show_text = not show_text
        elif c in ("h", "toggle_hud"):
            show_hud = not show_hud
        elif c == "1":
            animator.trigger("gaze_left")
        elif c == "2":
            animator.trigger("gaze_center")
        elif c == "3":
            animator.trigger("gaze_right")
        elif c == "0":
            animator.trigger("gaze_auto")
        elif c in ("q", "quit"):
            running = False

    def _handle_sig(_sig: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    tty_fd = sys.stdin.fileno() if sys.stdin.isatty() else None
    old_termios = None
    if tty_fd is not None:
        old_termios = termios.tcgetattr(tty_fd)
        tty.setcbreak(tty_fd)
        print(
            "Hotkeys: [g] God mode  [e] Evil grin  [a] Angry  [o] Ouch  "
            "[1/2/3/0] Gaze  [t] Text  [h] HUD  [c] Clear  [q] Quit"
        )

    fifo_fd = _setup_fifo(args.control_fifo)
    frame_dt = 1.0 / args.fps
    next_t = time.monotonic()

    try:
        while running and sink_proc.poll() is None:
            # Non-blocking terminal hotkeys
            if tty_fd is not None and select.select([tty_fd], [], [], 0.0)[0]:
                ch = os.read(tty_fd, 1).decode("utf-8", errors="ignore")
                _apply_command(ch)

            # Non-blocking external FIFO control commands
            if fifo_fd is not None and select.select([fifo_fd], [], [], 0.0)[0]:
                raw_cmd = os.read(fifo_fd, 256).decode("utf-8", errors="ignore")
                for line in raw_cmd.splitlines():
                    _apply_command(line)

            rms_norm, is_speaking, visible_words, current_word, latest_text = pipeline.snapshot()

            # Check ASR voice triggers
            for act in triggers.scan(latest_text):
                print(f"[voice-trigger] {act}")
                if act == "clear_text":
                    pipeline.clear_transcript()
                elif act == "angry":
                    animator.trigger("angry")
                else:
                    animator.trigger(act)

            face_state = animator.update(rms_norm, is_speaking, latest_text)
            face_rgba = face_gen.render(face_state)
            rgb_frame = compositor.compose(
                face_rgba=face_rgba,
                rms_norm=rms_norm,
                is_speaking=is_speaking,
                visible_words=visible_words,
                current_word=current_word,
                gasr_enabled=bool(args.gasr_bin and args.gasr_models),
                show_text=show_text,
                show_hud=show_hud,
                god_mode=face_state.god_mode,
            )

            assert sink_proc.stdin is not None
            try:
                sink_proc.stdin.write(rgb_frame.tobytes())
            except BrokenPipeError:
                break

            next_t += frame_dt
            sleep_for = next_t - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            elif sleep_for < -0.5:
                next_t = time.monotonic()
    finally:
        if tty_fd is not None and old_termios is not None:
            termios.tcsetattr(tty_fd, termios.TCSADRAIN, old_termios)
        if fifo_fd is not None:
            os.close(fifo_fd)
        pipeline.stop()
        if sink_proc.stdin:
            try:
                sink_proc.stdin.close()
            except OSError:
                pass
        sink_proc.terminate()
        sink_proc.wait(timeout=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
