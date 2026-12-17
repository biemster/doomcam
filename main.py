from __future__ import annotations
import argparse
import signal
import subprocess
import sys
import time
from .audio_asr import AudioAndGasrPipeline
from .compositor import FrameCompositor, VIRTUAL_H, VIRTUAL_W
from .doom_face import DoomFaceAnimator, ProceduralDoomFace


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Procedural Doomguy + gasr Zoom Virtual Webcam")
    p.add_argument("--device", default="/dev/video10", help="v4l2loopback device path")
    p.add_argument("--fps", type=int, default=30, help="Output framerate")
    p.add_argument("--scale", type=int, default=4, choices=(2, 3, 4), help="320x180 integer scale (4 => 1280x720)")
    p.add_argument("--pix-fmt", default="yuv420p", help="v4l2 pixel format (yuv420p or yuyv422)")
    p.add_argument("--gasr-bin", default=None, help="Path to compiled biemster/gasr binary")
    p.add_argument("--gasr-models", default=None, help="Path to gasr exported models dir")
    p.add_argument("--mic", default=None, help="PulseAudio/PipeWire source name for parec -d")
    p.add_argument("--preview", action="store_true", help="Open local ffplay window instead of writing v4l2")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_w, out_h = VIRTUAL_W * args.scale, VIRTUAL_H * args.scale

    if args.preview:
        sink_cmd = [
            "ffplay",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{out_w}x{out_h}",
            "-framerate",
            str(args.fps),
            "-window_title",
            "DoomCam Preview",
            "-i",
            "-",
        ]
    else:
        sink_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            str(args.fps),
            "-i",
            "-",
            "-f",
            "v4l2",
            "-pix_fmt",
            args.pix_fmt,
            args.device,
        ]

    sink_proc = subprocess.Popen(sink_cmd, stdin=subprocess.PIPE)
    pipeline = AudioAndGasrPipeline(
        gasr_bin=args.gasr_bin,
        gasr_models=args.gasr_models,
        mic_device=args.mic,
    )
    pipeline.start()

    face_gen = ProceduralDoomFace()
    animator = DoomFaceAnimator()
    compositor = FrameCompositor(scale=args.scale)

    running = True

    def _handle_sig(_sig: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    frame_dt = 1.0 / args.fps
    next_t = time.monotonic()

    try:
        while running and sink_proc.poll() is None:
            rms_norm, is_speaking, visible_words, latest_text = pipeline.snapshot()
            face_state = animator.update(rms_norm, is_speaking, latest_text)
            face_rgba = face_gen.render(face_state)
            rgb_frame = compositor.compose(
                face_rgba=face_rgba,
                rms_norm=rms_norm,
                is_speaking=is_speaking,
                visible_words=visible_words,
                gasr_enabled=bool(args.gasr_bin and args.gasr_models),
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
