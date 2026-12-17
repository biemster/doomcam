from __future__ import annotations
import json
import subprocess
import threading
import time
from dataclasses import dataclass, field
import numpy as np


@dataclass
class SpeechState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    rms_norm: float = 0.0
    is_speaking: bool = False
    final_words: list[str] = field(default_factory=list)
    partial_words: list[str] = field(default_factory=list)
    visible_count: int = 0
    last_word_reveal_t: float = 0.0
    last_activity_t: float = 0.0


class AudioAndGasrPipeline:
    """
    Reads 16kHz s16le mono PCM from PipeWire/PulseAudio (`parec`), computes
    zero-latency RMS speech energy for Doomguy lip-sync, and streams PCM into
    `biemster/gasr` for live word-by-word `--jsonl` transcription.
    """

    def __init__(
        self,
        gasr_bin: str | None,
        gasr_models: str | None,
        mic_device: str | None = None,
        fade_seconds: float = 5.0,
    ) -> None:
        self.gasr_bin = gasr_bin
        self.gasr_models = gasr_models
        self.mic_device = mic_device
        self.fade_seconds = fade_seconds
        self.state = SpeechState()
        self._stop = threading.Event()
        self._parec_proc: subprocess.Popen | None = None
        self._gasr_proc: subprocess.Popen | None = None
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        parec_cmd = [
            "parec",
            "--format=s16le",
            "--rate=16000",
            "--channels=1",
            "--latency-msec=40",
        ]
        if self.mic_device:
            parec_cmd.extend(["-d", self.mic_device])

        self._parec_proc = subprocess.Popen(
            parec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )

        if self.gasr_bin and self.gasr_models:
            gasr_cmd = [
                self.gasr_bin,
                self.gasr_models,
                "--stdin",
                "--vad",
                "--jsonl",
                "--mode",
                "natcon",
                "--chunk-t",
                "1",
                "--casc-chunk-t",
                "4",
                "--no-pass2-live",
                "--spoken-punct",
                "--ep",
            ]
            self._gasr_proc = subprocess.Popen(
                gasr_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            t_asr = threading.Thread(target=self._read_gasr_jsonl, daemon=True)
            t_asr.start()
            self._threads.append(t_asr)

            t_err = threading.Thread(target=self._drain_gasr_stderr, daemon=True)
            t_err.start()
            self._threads.append(t_err)

        t_audio = threading.Thread(target=self._pump_audio, daemon=True)
        t_audio.start()
        self._threads.append(t_audio)

    def stop(self) -> None:
        self._stop.set()
        for proc in (self._parec_proc, self._gasr_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def _pump_audio(self) -> None:
        assert self._parec_proc is not None and self._parec_proc.stdout is not None
        chunk_bytes = 640  # 20 ms @ 16kHz s16le mono
        noise_floor = 120.0
        hangover_until = 0.0

        while not self._stop.is_set():
            data = self._parec_proc.stdout.read(chunk_bytes)
            if not data:
                break

            # 1. Forward immediately to gasr stdin
            if self._gasr_proc is not None and self._gasr_proc.stdin is not None:
                try:
                    self._gasr_proc.stdin.buffer.write(data)
                    self._gasr_proc.stdin.buffer.flush()
                except BrokenPipeError:
                    pass

            # 2. Compute zero-latency vocal envelope
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
            if rms < noise_floor * 2.2:
                noise_floor = 0.96 * noise_floor + 0.04 * max(rms, 40.0)

            thresh = max(180.0, noise_floor * 2.6)
            now = time.monotonic()
            if rms > thresh:
                hangover_until = now + 0.14
            speaking = now < hangover_until
            rms_norm = float(np.clip((rms - noise_floor) / max(noise_floor * 8.0, 2200.0), 0.0, 1.0))

            with self.state.lock:
                self.state.rms_norm = 0.55 * rms_norm + 0.45 * self.state.rms_norm
                self.state.is_speaking = speaking
                if speaking:
                    self.state.last_activity_t = now

    def _read_gasr_jsonl(self) -> None:
        assert self._gasr_proc is not None and self._gasr_proc.stdout is not None
        for line in self._gasr_proc.stdout:
            if self._stop.is_set():
                break
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = evt.get("type")
            now = time.monotonic()
            with self.state.lock:
                if etype == "partial":
                    text = evt.get("pass1", "").strip()
                    self.state.partial_words = text.split() if text else []
                    self.state.last_activity_t = now
                elif etype == "final":
                    text = evt.get("text", "").strip()
                    if text:
                        self.state.final_words.extend(text.split())
                        # Keep bounded rolling history
                        if len(self.state.final_words) > 60:
                            overflow = len(self.state.final_words) - 60
                            self.state.final_words = self.state.final_words[overflow:]
                            self.state.visible_count = max(0, self.state.visible_count - overflow)
                    self.state.partial_words = []
                    self.state.visible_count = min(
                        max(self.state.visible_count, len(self.state.final_words)),
                        len(self.state.final_words),
                    )
                    self.state.last_activity_t = now

    def _drain_gasr_stderr(self) -> None:
        assert self._gasr_proc is not None and self._gasr_proc.stderr is not None
        for line in self._gasr_proc.stderr:
            if self._stop.is_set():
                break
            # Surface critical startup messages in terminal
            if line.strip():
                print(f"[gasr] {line.rstrip()}")

    def snapshot(self) -> tuple[float, bool, list[str], str]:
        """Return (rms_norm, is_speaking, visible_words, full_latest_text)."""
        now = time.monotonic()
        with self.state.lock:
            all_words = self.state.final_words + self.state.partial_words

            # Clear old captions cleanly after silence timeout
            if (
                all_words
                and not self.state.is_speaking
                and (now - self.state.last_activity_t) > self.fade_seconds
            ):
                self.state.final_words.clear()
                self.state.partial_words.clear()
                self.state.visible_count = 0
                all_words = []

            # Word-by-word reveal cadence (~55 ms per word pop-in)
            if self.state.visible_count > len(all_words):
                self.state.visible_count = len(all_words)
            elif self.state.visible_count < len(all_words):
                if now - self.state.last_word_reveal_t >= 0.055:
                    self.state.visible_count += 1
                    self.state.last_word_reveal_t = now

            visible = all_words[: self.state.visible_count]
            latest_text = " ".join(all_words)
            return self.state.rms_norm, self.state.is_speaking, visible, latest_text
