"""Local speech I/O: faster-whisper STT, optional torch-directml Whisper (AMD GPU), Piper TTS."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
import zipfile
from enum import Enum
from pathlib import Path
from typing import Callable, Protocol
import urllib.request

import brain


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "BLUE-Voice-Setup/1.0"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        out.write(resp.read())

import numpy as np
import sounddevice as sd
import webrtcvad

PROJECT_ROOT = Path(__file__).resolve().parent
VENDOR = PROJECT_ROOT / "vendor"
PIPER_DIR = VENDOR / "piper"
SAMPLE_RATE = 16_000
VAD_FRAME_MS = 20
VAD_FRAME_SAMPLES = int(SAMPLE_RATE * VAD_FRAME_MS / 1000)
WAKE_PHRASE = "hey blue"
WAKE_MODEL = "tiny.en"
COMMAND_MODEL = "medium"

PIPER_RELEASE = (
    "https://github.com/rhasspy/piper/releases/download/"
    "2023.11.14-2/piper_windows_amd64.zip"
)
# Repo layout changed: voices live under en/en_US/<voice>/quality/ (was en/en_US-lessac/...).
PIPER_VOICE_ONNX = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/"
    "en_US-lessac-medium.onnx"
)
PIPER_VOICE_JSON = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/"
    "en_US-lessac-medium.onnx.json"
)


class VoiceStatus(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"


ptt_held = threading.Event()
_shutdown_requested = threading.Event()
_piper_exe_cache: Path | None = None
_piper_cwd_cache: Path | None = None


_last_printed_status: VoiceStatus | None = None


def set_status(s: VoiceStatus) -> None:
    global _last_printed_status
    if s != _last_printed_status:
        print(f"[{s.value}]", flush=True)
        _last_printed_status = s


def request_shutdown() -> None:
    """Signal the voice loop to exit cleanly (e.g. system tray)."""
    _shutdown_requested.set()


def clear_shutdown_request() -> None:
    _shutdown_requested.clear()


def ensure_piper_installed() -> tuple[Path, Path, Path]:
    """Return (piper_exe, piper_workdir, model_onnx)."""
    global _piper_exe_cache, _piper_cwd_cache
    PIPER_DIR.mkdir(parents=True, exist_ok=True)
    model_path = PIPER_DIR / "en_US-lessac-medium.onnx"
    json_path = PIPER_DIR / "en_US-lessac-medium.onnx.json"

    if _piper_exe_cache and _piper_exe_cache.is_file():
        return _piper_exe_cache, _piper_cwd_cache or _piper_exe_cache.parent, model_path

    have_exe = list(PIPER_DIR.rglob("piper.exe"))
    if not have_exe:
        zip_path = PIPER_DIR / "piper_windows_amd64.zip"
        print("[Voice] Downloading Piper for Windows...", flush=True)
        _download_file(PIPER_RELEASE, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(PIPER_DIR)
        zip_path.unlink(missing_ok=True)
        have_exe = list(PIPER_DIR.rglob("piper.exe"))
    if not have_exe:
        raise RuntimeError("piper.exe not found after extract, sir.")

    piper_exe = have_exe[0]
    piper_cwd = piper_exe.parent
    _piper_exe_cache = piper_exe
    _piper_cwd_cache = piper_cwd

    if not model_path.is_file():
        print("[Voice] Downloading Piper voice en_US-lessac-medium...", flush=True)
        _download_file(PIPER_VOICE_ONNX, model_path)
    if not json_path.is_file():
        _download_file(PIPER_VOICE_JSON, json_path)

    return piper_exe, piper_cwd, model_path


def _strip_for_speech(text: str, max_chars: int = 3500) -> str:
    text = brain.extract_user_facing_reply(text)
    text = re.sub(r"BLUE_ACTION:.*", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"\[Action\].*", "", text, flags=re.DOTALL)
    text = re.sub(r"\[Done\].*", "", text, flags=re.DOTALL)
    text = re.sub(r"[`*_#]+", "", text)
    text = text.strip()
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."
    return text or "Done, sir."


def synthesize_to_wav(text: str, output_wav: Path) -> None:
    """Synthesize speech with Piper to a WAV file (does not play audio)."""
    text = _strip_for_speech(text)
    piper_exe, piper_cwd, model_path = ensure_piper_installed()
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(piper_exe),
            "--model",
            str(model_path.resolve()),
            "--output_file",
            str(output_wav.resolve()),
        ],
        input=text.encode("utf-8"),
        cwd=str(piper_cwd),
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Piper failed: {err}")


def speak(text: str) -> None:
    text = _strip_for_speech(text)
    wav_path = PIPER_DIR / "_last_speech.wav"
    synthesize_to_wav(text, wav_path)

    ffplay = shutil.which("ffplay")
    if ffplay:
        subprocess.run(
            [
                ffplay,
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                str(wav_path.resolve()),
            ],
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    else:
        import winsound

        winsound.PlaySound(str(wav_path.resolve()), winsound.SND_FILENAME | winsound.SND_SYNC)


class _Transcriber(Protocol):
    def transcribe(self, pcm_int16: np.ndarray) -> str: ...


def _audio_f32(pcm_int16: np.ndarray) -> np.ndarray:
    return pcm_int16.astype(np.float32) / 32768.0


class _FasterTranscriber:
    def __init__(self, model: object) -> None:
        self._model = model

    def transcribe(self, pcm_int16: np.ndarray) -> str:
        audio = _audio_f32(pcm_int16)
        parts: list[str] = []
        for seg in self._model.transcribe(
            audio,
            language="en",
            beam_size=1,
            vad_filter=True,
        )[0]:
            parts.append(seg.text)
        return " ".join(parts).strip()


def _load_faster_whisper(model_size: str) -> _FasterTranscriber:
    from faster_whisper import WhisperModel

    last: BaseException | None = None
    for device, ctype in (("cuda", "float16"), ("cpu", "int8"), ("cpu", "default")):
        try:
            m = WhisperModel(
                model_size,
                device=device,
                compute_type=ctype,
            )
            print(
                f"[Voice] faster-whisper {model_size!r} on {device} ({ctype}).",
                flush=True,
            )
            return _FasterTranscriber(m)
        except BaseException as e:
            last = e
            continue
    raise RuntimeError(
        f"Could not load faster-whisper {model_size!r}, sir. Last error: {last}"
    ) from last


class _TorchDmlWhisper:
    """OpenAI Whisper medium on torch-directml (uses DirectML for AMD dGPUs on Windows)."""

    def __init__(self) -> None:
        import torch_directml
        import whisper

        self._model = whisper.load_model(COMMAND_MODEL)
        self._device = torch_directml.device()
        self._model = self._model.to(self._device)

    def transcribe(self, pcm_int16: np.ndarray) -> str:
        audio = _audio_f32(pcm_int16)
        try:
            result = self._model.transcribe(
                audio,
                language="en",
                fp16=True,
                condition_on_previous_text=False,
            )
        except Exception:
            result = self._model.transcribe(
                audio,
                language="en",
                fp16=False,
                condition_on_previous_text=False,
            )
        return (result.get("text") or "").strip()


def _try_torch_directml_command() -> _Transcriber | None:
    if os.environ.get("BLUE_WHISPER_DISABLE_TORCH_DML", "").lower() in ("1", "true", "yes"):
        return None
    try:
        t = _TorchDmlWhisper()
        print("[Voice] Command STT: OpenAI Whisper medium on torch-directml (GPU), sir.", flush=True)
        return t
    except BaseException as e:
        brief = str(e).strip().splitlines()[0]
        if len(brief) > 160:
            brief = brief[:157] + "..."
        print(
            f"[Voice] torch-directml / OpenAI Whisper not available ({brief}). "
            "Falling back to faster-whisper on CPU/CUDA.",
            flush=True,
        )
        return None


def create_wake_transcriber() -> _Transcriber:
    return _load_faster_whisper(WAKE_MODEL)


def create_command_transcriber() -> _Transcriber:
    """Prefer DirectML-class GPU via torch-directml + Whisper; else faster-whisper medium."""
    dml = _try_torch_directml_command()
    if dml is not None:
        return dml
    print(
        "[Voice] Note: faster-whisper does not ship a DirectML EP; using CPU or CUDA.",
        flush=True,
    )
    return _load_faster_whisper(COMMAND_MODEL)


def is_wake_phrase(text: str) -> bool:
    t = re.sub(r"[^a-z0-9\s]", "", text.lower())
    return WAKE_PHRASE in t


def activation_beep() -> None:
    try:
        import winsound

        winsound.Beep(880, 100)
        time.sleep(0.04)
        winsound.Beep(1174, 100)
    except Exception:
        print("\a", flush=True)


def record_voiced_segment(
    vad: webrtcvad.Vad,
    *,
    max_seconds: float,
    end_silence_ms: int,
    start_on_speech: bool,
) -> np.ndarray:
    frames: list[bytes] = []
    silence_run = 0
    speech_seen = not start_on_speech
    max_frames = int(max_seconds * SAMPLE_RATE / VAD_FRAME_SAMPLES)

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=VAD_FRAME_SAMPLES,
    ) as stream:
        for _ in range(max_frames):
            data, _ = stream.read(VAD_FRAME_SAMPLES)
            if len(data) < VAD_FRAME_SAMPLES * 2:
                break
            is_speech = vad.is_speech(data, SAMPLE_RATE)
            if is_speech:
                speech_seen = True
                silence_run = 0
            elif speech_seen:
                silence_run += VAD_FRAME_MS
            frames.append(data)
            if speech_seen and silence_run >= end_silence_ms:
                break

    if start_on_speech and not speech_seen:
        return np.array([], dtype=np.int16)
    if not frames:
        return np.array([], dtype=np.int16)
    return np.frombuffer(b"".join(frames), dtype=np.int16)


def record_until_silence_command(vad: webrtcvad.Vad, max_seconds: float = 25.0) -> np.ndarray:
    return record_voiced_segment(
        vad,
        max_seconds=max_seconds,
        end_silence_ms=900,
        start_on_speech=True,
    )


def record_while_ptt_held(vad: webrtcvad.Vad, max_seconds: float = 30.0) -> np.ndarray:
    frames: list[bytes] = []
    max_frames = int(max_seconds * SAMPLE_RATE / VAD_FRAME_SAMPLES)
    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=VAD_FRAME_SAMPLES,
    ) as stream:
        for _ in range(max_frames):
            if not ptt_held.is_set():
                break
            data, _ = stream.read(VAD_FRAME_SAMPLES)
            frames.append(data)
    if not frames:
        return np.array([], dtype=np.int16)
    return np.frombuffer(b"".join(frames), dtype=np.int16)


def _start_ptt_listener() -> None:
    try:
        from pynput import keyboard
    except ImportError:
        print("[Voice] pynput missing; space PTT disabled, sir.", flush=True)
        return

    def on_press(key: object) -> None:
        if key is keyboard.Key.space:
            ptt_held.set()

    def on_release(key: object) -> None:
        if key is keyboard.Key.space:
            ptt_held.clear()

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.daemon = True
    listener.start()


def run_interaction_loop(
    *,
    process_transcript: Callable[[str], str],
    shutdown_phrases: frozenset[str] | None = None,
    on_before_shutdown: Callable[[], None] | None = None,
    wake_day_briefing: Callable[[], str] | None = None,
) -> None:
    shutdown_phrases = shutdown_phrases or frozenset(
        {"shutdown", "shut down", "exit", "quit blue", "go offline"}
    )

    ensure_piper_installed()
    vad = webrtcvad.Vad(2)
    wake_tr = create_wake_transcriber()
    cmd_tr = create_command_transcriber()
    _start_ptt_listener()

    print(
        f"[Voice] Say '{WAKE_PHRASE}' or hold SPACE. All STT/TTS is local (no cloud).",
        flush=True,
    )
    set_status(VoiceStatus.IDLE)

    while True:
        if _shutdown_requested.is_set():
            _shutdown_requested.clear()
            print("[Voice] Shutdown requested.", flush=True)
            if on_before_shutdown:
                on_before_shutdown()
            raise SystemExit(0)
        try:
            if ptt_held.is_set():
                set_status(VoiceStatus.LISTENING)
                activation_beep()
                pcm = record_while_ptt_held(vad)
                if pcm.size == 0:
                    set_status(VoiceStatus.IDLE)
                    continue
                text = cmd_tr.transcribe(pcm)
                print(f"[Transcript] {text!r}", flush=True)
            else:
                set_status(VoiceStatus.IDLE)
                pcm_idle = record_voiced_segment(
                    vad,
                    max_seconds=4.0,
                    end_silence_ms=500,
                    start_on_speech=True,
                )
                if pcm_idle.size == 0:
                    time.sleep(0.02)
                    continue
                wake_text = wake_tr.transcribe(pcm_idle)
                print(f"[Heard] {wake_text!r}", flush=True)
                if not is_wake_phrase(wake_text):
                    continue

                activation_beep()
                if wake_day_briefing:
                    brief = wake_day_briefing()
                    if brief.strip():
                        set_status(VoiceStatus.SPEAKING)
                        speak(brief.strip())
                set_status(VoiceStatus.LISTENING)
                pcm = record_until_silence_command(vad)
                if pcm.size == 0:
                    set_status(VoiceStatus.IDLE)
                    continue
                text = cmd_tr.transcribe(pcm)
                print(f"[Transcript] {text!r}", flush=True)

            low = text.lower().strip()
            if not low:
                set_status(VoiceStatus.IDLE)
                continue
            if any(p in low for p in shutdown_phrases):
                speak("Acknowledged, sir. Blue going offline.")
                if on_before_shutdown:
                    on_before_shutdown()
                raise SystemExit(0)

            set_status(VoiceStatus.THINKING)
            reply = process_transcript(text)
            if reply.strip():
                print(f"[Reply]\n{reply.strip()}\n", flush=True)
            set_status(VoiceStatus.SPEAKING)
            speak(reply)
            set_status(VoiceStatus.IDLE)

        except KeyboardInterrupt:
            print("\n[Voice] Interrupted. Goodbye, sir.", flush=True)
            if on_before_shutdown:
                on_before_shutdown()
            raise SystemExit(0) from None
