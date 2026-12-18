from __future__ import annotations
import json
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
import numpy as np

DEFAULT_WORDS_GASR_FLAGS = [
    "--stdin",
    "--words",
    "--mode", "natcon",
    "--prior-w-pass1", "0.26",
]

DEFAULT_JSONL_GASR_FLAGS = [
    "--stdin",
    "--vad",
    "--jsonl",
    "--mode", "natcon",
    "--chunk-t", "1",
    "--casc-chunk-t", "4",
    "--no-pass2-live",
    "--spoken-punct",
    "--ep",
]


def build_gasr_flags(
    custom_flags: str | None,
    replace_defaults: bool = False,
    gasr_format: str = "auto",
) -> list[str]:
    extra = shlex.split(custom_flags) if custom_flags else []
    if replace_defaults:
        return extra

    use_jsonl = gasr_format == "jsonl" or (gasr_format == "auto" and "--jsonl" in extra)
    merged = list(DEFAULT_JSONL_GASR_FLAGS if use_jsonl else DEFAULT_WORDS_GASR_FLAGS)
    i = 0
    while i < len(extra):
        tok = extra[i]
        has_val = (
            tok.startswith("--")
            and "=" not in tok
            and (i + 1 < len(extra))
            and not extra[i + 1].startswith("-")
        )
        # Override same-named value flag cleanly if present in defaults
        if tok in merged and has_val:
            idx = merged.index(tok)
            if idx + 1 < len(merged):
                merged[idx + 1] = extra[i + 1]
            i += 2
        elif tok not in merged:
            merged.append(tok)
            if has_val:
                merged.append(extra[i + 1])
                i += 2
            else:
                i += 1
        else:
            i += 1
    return merged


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
    instant_word_mode: bool = False


class AudioAndGasrPipeline:
    def __init__(
        self,
        gasr_bin: str | None,
        gasr_models: str | None,
        mic_device: str | None = None,
        gasr_flags: str | None = None,
        replace_gasr_flags: bool = False,
        gasr_format: str = "auto",
        fade_seconds: float = 3.0,
    ) -> None:
        self.gasr_bin = gasr_bin
        self.gasr_models = gasr_models
        self.mic_device = mic_device
        self.gasr_flags = build_gasr_flags(
            gasr_flags,
            replace_defaults=replace_gasr_flags,
            gasr_format=gasr_format,
        )
        self.gasr_format = gasr_format
        self.fade_seconds = fade_seconds
        self.state = SpeechState()
        self._stop = threading.Event()
        self._parec_proc: subprocess.Popen | None = None
        self._gasr_proc: subprocess.Popen | None = None

    def start(self) -> None:
        parec_cmd = [
            "parec",
            "--format=s16le",
            "--rate=16000",
            "--channels=1",
            "--latency-msec=60",
        ]
        if self.mic_device:
            parec_cmd.extend(["-d", self.mic_device])

        self._parec_proc = subprocess.Popen(
            parec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )

        if self.gasr_bin and self.gasr_models:
            gasr_cmd = [self.gasr_bin, self.gasr_models, *self.gasr_flags]
            print(f"[gasr] launching: {' '.join(gasr_cmd)}")
            self._gasr_proc = subprocess.Popen(
                gasr_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            threading.Thread(target=self._read_gasr_stdout, daemon=True).start()
            threading.Thread(target=self._drain_gasr_stderr, daemon=True).start()

        threading.Thread(target=self._pump_audio, daemon=True).start()

    def clear_transcript(self) -> None:
        with self.state.lock:
            self.state.final_words.clear()
            self.state.partial_words.clear()
            self.state.visible_count = 0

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
        read_fn = getattr(self._parec_proc.stdout, "read1", self._parec_proc.stdout.read)
        chunk_bytes = 1920  # up to 60ms @ 16kHz s16le mono; returns immediately on arrival
        noise_floor = 120.0
        hangover_until = 0.0

        while not self._stop.is_set():
            data = read_fn(chunk_bytes)
            if not data:
                break

            if self._gasr_proc is not None and self._gasr_proc.stdin is not None:
                try:
                    self._gasr_proc.stdin.buffer.write(data)
                    self._gasr_proc.stdin.buffer.flush()
                except BrokenPipeError:
                    pass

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

    def _read_gasr_stdout(self) -> None:
        assert self._gasr_proc is not None and self._gasr_proc.stdout is not None
        while not self._stop.is_set():
            raw_line = self._gasr_proc.stdout.readline()
            if not raw_line:
                break
            if self._stop.is_set():
                break
            line = raw_line.strip()
            if not line:
                continue

            use_json = self.gasr_format == "jsonl" or (
                self.gasr_format == "auto" and line.startswith("{")
            )
            now = time.monotonic()

            if use_json:
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    continue
                etype = evt.get("type")
                with self.state.lock:
                    if etype == "word":
                        w = str(evt.get("word") or evt.get("text") or "").strip()
                        if w:
                            self.state.instant_word_mode = True
                            self.state.final_words.append(w)
                            self._trim_history_locked()
                            self.state.visible_count = len(self.state.final_words)
                            self.state.last_activity_t = now
                    elif etype == "partial":
                        text = str(evt.get("pass1", "")).strip()
                        self.state.partial_words = text.split() if text else []
                        self.state.last_activity_t = now
                    elif etype == "final":
                        text = str(evt.get("text", "")).strip()
                        if text:
                            self.state.final_words.extend(text.split())
                            self._trim_history_locked()
                        self.state.partial_words = []
                        self.state.visible_count = min(
                            max(self.state.visible_count, len(self.state.final_words)),
                            len(self.state.final_words),
                        )
                        self.state.last_activity_t = now
            else:
                # Real-time one-line-per-word mode from gasr
                words = line.split()
                if words:
                    with self.state.lock:
                        self.state.instant_word_mode = True
                        self.state.final_words.extend(words)
                        self._trim_history_locked()
                        self.state.partial_words = []
                        self.state.visible_count = len(self.state.final_words)
                        self.state.last_activity_t = now

    def _trim_history_locked(self) -> None:
        if len(self.state.final_words) > 60:
            overflow = len(self.state.final_words) - 60
            self.state.final_words = self.state.final_words[overflow:]
            self.state.visible_count = max(0, self.state.visible_count - overflow)

    def _drain_gasr_stderr(self) -> None:
        assert self._gasr_proc is not None and self._gasr_proc.stderr is not None
        for line in self._gasr_proc.stderr:
            if self._stop.is_set():
                break
            if line.strip():
                print(f"[gasr] {line.rstrip()}")

    def snapshot(self) -> tuple[float, bool, list[str], str, str]:
        """Return (rms_norm, is_speaking, visible_words, current_word, latest_text)."""
        now = time.monotonic()
        with self.state.lock:
            all_words = self.state.final_words + self.state.partial_words

            if (
                all_words
                and not self.state.is_speaking
                and (now - self.state.last_activity_t) > self.fade_seconds
            ):
                self.state.final_words.clear()
                self.state.partial_words.clear()
                self.state.visible_count = 0
                all_words = []

            if self.state.visible_count > len(all_words):
                self.state.visible_count = len(all_words)
            elif self.state.visible_count < len(all_words):
                if self.state.instant_word_mode or (now - self.state.last_word_reveal_t >= 0.055):
                    self.state.visible_count += 1
                    self.state.last_word_reveal_t = now

            visible = all_words[: self.state.visible_count]
            current_word = visible[-1] if visible else ""
            latest_text = " ".join(all_words)
            return self.state.rms_norm, self.state.is_speaking, visible, current_word, latest_text
