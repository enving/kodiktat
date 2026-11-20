"""Shared dictation core: config, recording, transcription, typing."""
import io
import json
import logging
import logging.handlers
import subprocess
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np
import requests
import sounddevice as sd
import sys
from pynput import keyboard

SAMPLE_RATE = 16000
CHANNELS = 1

# One fallback attempt per take, only after actual all-zero input samples.
FALLBACK_SILENCE_SECONDS = 3.0
FALLBACK_PROBE_SECONDS = 0.6
FALLBACK_MAX_INPUTS = 8
FALLBACK_POLL_SECONDS = 0.05
SIGNAL_PEAK = 300

PROVIDERS = {
    "groq": {
        "label":         "Groq",
        "url":           "https://api.groq.com/openai/v1/audio/transcriptions",
        "models_url":    "https://api.groq.com/openai/v1/models",
        "key_field":     "api_key",
        "key_prefix":    "gsk_",
        "default_model": "whisper-large-v3-turbo",
        "models": [
            ("whisper-large-v3-turbo (fastest)",   "whisper-large-v3-turbo"),
            ("whisper-large-v3 (most accurate)",    "whisper-large-v3"),
        ],
        "is_local":      False,
    },
    "openai": {
        "label":         "OpenAI",
        "url":           "https://api.openai.com/v1/audio/transcriptions",
        "models_url":    "https://api.openai.com/v1/models",
        "key_field":     "openai_api_key",
        "key_prefix":    "sk-",
        "default_model": "gpt-4o-mini-transcribe",
        "models": [
            ("gpt-4o-mini-transcribe (fast · cheap)", "gpt-4o-mini-transcribe"),
            ("gpt-4o-transcribe (best quality)",      "gpt-4o-transcribe"),
            ("whisper-1 (classic)",                   "whisper-1"),
        ],
        "is_local":      False,
    },
    "yorik": {
        "label":         "Yorik (home server)",
        "url":           "http://127.0.0.1:8000/v1/audio/transcriptions",
        "models_url":    None,
        "key_field":     "yorik_token",
        "key_prefix":    "yk_",
        "default_model": "parakeet",
        "models": [("Yorik's configured engine (Parakeet, CPU)", "parakeet")],
        "is_local":      False,
        "url_field":     "yorik_url",   # base URL, editable in Settings
    },
    "parakeet_local": {
        "label":         "Local (Parakeet DE/EN, CPU offline)",
        "url":           None,
        "models_url":    None,
        "key_field":     None,
        "key_prefix":    None,
        "default_model": "parakeet-tdt-0.6b-v3-int8",
        "models": [
            ("Parakeet v3 (multilingual, int8)", "parakeet-tdt-0.6b-v3-int8"),
            ("Primeline (German, int8)", "parakeet-primeline-int8"),
        ],
        "is_local":      True,
    },
}

# Backward-compat aliases used elsewhere in the codebase.
DEFAULT_PROVIDER = "parakeet_local"
DEFAULT_MODEL    = PROVIDERS[DEFAULT_PROVIDER]["default_model"]
GROQ_URL         = PROVIDERS["groq"]["url"]
GROQ_MODELS_URL  = PROVIDERS["groq"]["models_url"]

CONFIG_DIR = Path.home() / ".config" / "dictate"
CONFIG_PATH = CONFIG_DIR / "config.json"
LOG_PATH = Path.home() / ".local" / "state" / "dictate" / "dictate.log"

log = logging.getLogger("dictate")


def setup_logging():
    """Every recording leaves one line in LOG_PATH, so a dictation that went
    nowhere can be traced afterwards. Never logs transcribed text."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    h = logging.handlers.RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=2)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)

def _keys(*names):
    return {k for k in (getattr(keyboard.Key, n, None) for n in names) if k is not None}


KEY_MAP = {f"f{i}": _keys(f"f{i}") for i in range(1, 13)}
KEY_MAP = {k: v for k, v in KEY_MAP.items() if v}

KEY_MAP.update({
    name: keys for name, keys in {
        "pause":       _keys("pause"),
        "scroll_lock": _keys("scroll_lock"),
        "insert":      _keys("insert"),
        "home":        _keys("home"),
        "end":         _keys("end"),
        "page_up":     _keys("page_up"),
        "page_down":   _keys("page_down"),
        "caps_lock":   _keys("caps_lock"),
        "ctrl":        _keys("ctrl", "ctrl_l", "ctrl_r"),
        "ctrl_l":      _keys("ctrl_l"),
        "ctrl_r":      _keys("ctrl_r"),
        "alt":         _keys("alt", "alt_l", "alt_r"),
        "alt_l":       _keys("alt_l"),
        "alt_r":       _keys("alt_r", "alt_gr"),
        "shift":       _keys("shift", "shift_l", "shift_r"),
        "super":       _keys("cmd", "cmd_l", "cmd_r"),
        "cmd_double_tap": _keys("cmd", "cmd_l", "cmd_r"),
        "mouse_back":    {("mouse", "back")},
        "mouse_forward": {("mouse", "forward")},
        "mouse_side":    {("mouse", "side")},
        "mouse_extra":   {("mouse", "extra")},
        "mouse_task":    {("mouse", "task")},
    }.items() if keys
})

DEFAULT_CONFIG = {
    "provider":              DEFAULT_PROVIDER,
    "api_key":               "",   # Groq key (kept name for backward compat)
    "openai_api_key":        "",   # OpenAI key
    "mode":                  "ptt",
    "key":                   "f9",
    "model":                 DEFAULT_MODEL,
    "threshold":             0.0,
    "dji_button_enabled":    False,  # macOS: USB-HID-Verbindungstaste des DJI Mic Mini

    "local_stt_num_threads": 4,
    "local_stt_language":    "auto",  # auto/en: v3 automatic detection; de: Primeline
    "yorik_url":             "http://127.0.0.1:8000",  # Yorik base URL (provider "yorik")
    "yorik_token":           "",   # personal API token from Yorik Settings → API tokens
}


def provider_url(cfg, p):
    """Endpoint URL for an HTTP provider; Yorik's comes from the config."""
    if p.get("url_field"):
        base = (cfg.get(p["url_field"]) or "").strip().rstrip("/")
        if base:
            return base + "/v1/audio/transcriptions"
    return p["url"]


def provider_key(cfg):
    """Return a truthy value iff the selected provider is ready to use.

    HTTP providers need an API key. The local provider is 'ready' when the
    ONNX model files have been downloaded — no key, no network.
    """
    provider = cfg.get("provider", DEFAULT_PROVIDER)
    p = PROVIDERS.get(provider, PROVIDERS[DEFAULT_PROVIDER])
    if p.get("is_local"):
        try:
            import local_stt
            return "installed" if local_stt.model_installed(local_language(cfg)) else ""
        except ImportError:
            return ""
    return cfg.get(p["key_field"], "")


def local_language(cfg):
    """Migrate explicit legacy Primeline selection; never infer de from speech.

    An explicit language takes precedence over the legacy model display field.
    """
    import local_stt
    language = cfg.get("local_stt_language")
    if language is None:
        language = "de" if cfg.get("model") == "parakeet-primeline-int8" else "auto"
    local_stt.model_info(language)  # fail visibly for invalid modes
    return language


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            saved = json.loads(CONFIG_PATH.read_text())
            cfg.update(saved)
            if "local_stt_language" not in saved:
                cfg["local_stt_language"] = local_language(saved)
        except Exception:
            pass
    return cfg


def save_config(cfg):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
    try:
        CONFIG_PATH.chmod(0o600)
    except Exception:
        pass


def notify(msg, urgency="normal", timeout_ms=1500):
    try:
        subprocess.run(
            ["notify-send", "-u", urgency, "-t", str(timeout_ms), "Dictate", msg],
            check=False,
        )
    except FileNotFoundError:
        pass


def type_text(text):
    if not text:
        return
    # xdotool respects the active XKB layout (correct German umlauts, no y/z
    # swap on QWERTZ). Prefer it on X11 where it actually works. On Wayland,
    # native windows ignore XTEST so we must fall back to ydotool, which
    # writes raw US-QWERTY scancodes via /dev/uinput — layout-agnostic and
    # therefore wrong for non-US keyboards, but there is no better option
    # for global typing into native Wayland windows today.
    import os
    if os.name == "nt" or sys.platform == "darwin":
        # Windows / macOS: no xdotool or ydotool; pynput types through the
        # OS input API and respects the active keyboard layout.
        keyboard.Controller().type(text)
        return
    on_x11 = os.environ.get("XDG_SESSION_TYPE") == "x11"
    tools = ["xdotool", "ydotool"] if on_x11 else ["ydotool", "xdotool"]
    for tool in tools:
        try:
            if tool == "xdotool":
                r = subprocess.run(["xdotool", "type", "--delay", "0", "--", text], check=False)
            else:
                r = subprocess.run(
                    ["ydotool", "type", "--key-delay", "0", "--", text],
                    check=False,
                    stderr=subprocess.DEVNULL,
                )
            if r.returncode != 0:
                log.error("%s exited with %s — text not typed", tool, r.returncode)
                notify(f"Typing failed ({tool} exit {r.returncode})", urgency="critical", timeout_ms=5000)
            return
        except FileNotFoundError:
            continue


def _close_input(stream):
    # close must still run when stop fails, e.g. after unplugging a device.
    try:
        stream.stop()
    except Exception:
        log.exception("stopping input stream failed")
    try:
        stream.close()
    except Exception:
        log.exception("closing input stream failed")


class _RecordingInput:
    def __init__(self, take, device):
        self.stream = None
        self.name = str(device)
        self.silent_frames = 0
        self.signal = threading.Event()
        self.peaks = deque(maxlen=500)
        # Probes must not grow into another recording, even if start stalls.
        self.buffer = [] if device is None else deque(maxlen=16)
        self.take = take

    def callback(self, indata, n, time_info, status):
        if not indata.size:
            return
        # int16 abs(-32768) overflows; widen before measuring.
        peak = int(np.abs(indata.astype(np.int32)).max())
        with self.take.lock:
            if self.take.closed:
                return
            self.silent_frames = self.silent_frames + len(indata) if peak == 0 else 0
            self.peaks.append((time.monotonic(), peak))
            if peak >= SIGNAL_PEAK:
                self.signal.set()
            if self.take.source is self:
                self.take.frames.append(indata.copy())
            else:
                self.buffer.append(indata.copy())


class _RecordingTake:
    def __init__(self):
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.finishing = False
        self.closed = False
        self.source = None
        self.frames = []
        self.worker = None


class Recorder:
    """Each take owns its frames, streams and cancellation event. Device search
    and cleanup never hold the recorder lock used by the GUI. Detached takes
    can finish independently, including the caller's trailing buffer."""

    def __init__(self):
        self._take = None
        self.lock = threading.Lock()
        # A slow driver from an old take must not spawn overlapping searches.
        self._search_lock = threading.Lock()

    @property
    def recording(self):
        with self.lock:
            return self._take is not None

    @property
    def input_name(self):
        with self.lock:
            take = self._take
        if take is not None:
            with take.lock:
                if take.source is not None:
                    return take.source.name
        return "?"

    @staticmethod
    def _open_input(take, device=None):
        source = _RecordingInput(take, device)
        try:
            kwargs = {} if device is None else {"device": device}
            source.stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16",
                blocksize=800, callback=source.callback, **kwargs)
            source.stream.start()
            try:
                source.name = sd.query_devices(source.stream.device)["name"]
            except Exception:
                source.name = str(source.stream.device)
            return source
        except Exception:
            if source.stream is not None:
                _close_input(source.stream)
            raise

    def start(self):
        with self.lock:
            if self._take is not None:
                return
            take = self._take = _RecordingTake()
        try:
            source = self._open_input(take)
        except Exception:
            take.cancelled.set()
            with self.lock:
                if self._take is take:
                    self._take = None
            raise
        with take.lock:
            accepted = not take.closed and not take.cancelled.is_set()
            if accepted:
                take.source = source
                take.frames.extend(source.buffer)
                source.buffer.clear()
        if not accepted:
            _close_input(source.stream)
            return
        log.info("recording from input: %s", source.name)
        take.worker = threading.Thread(target=self._watch_silence, args=(take,), daemon=True)
        take.worker.start()

    @staticmethod
    def _silent(take, source):
        # Caller holds take.lock. Quiet room noise must not switch microphones.
        return (not take.cancelled.is_set() and take.source is source
                and source.silent_frames >= SAMPLE_RATE * FALLBACK_SILENCE_SECONDS)

    def _watch_silence(self, take):
        while not take.cancelled.wait(FALLBACK_POLL_SECONDS):
            with take.lock:
                source = take.source
                silent = self._silent(take, source)
            if not silent:
                continue
            if not self._search_lock.acquire(timeout=FALLBACK_POLL_SECONDS):
                continue
            try:
                with take.lock:
                    if not self._silent(take, source):
                        continue
                self._find_input(take, source)
            except Exception:
                log.exception("Mikrofon-Fallback: Gerätesuche fehlgeschlagen; Eingang bleibt erhalten")
            finally:
                self._search_lock.release()
            return  # At most one scan per recording, including failure/no signal.

    def _find_input(self, take, original):
        devices = sd.query_devices()
        candidates = [(i, d["name"]) for i, d in enumerate(devices)
                      if d["max_input_channels"] > 0 and i != original.stream.device]
        log.warning("Mikrofon-Fallback: %.1f s digitale Stille bei %s; "
                    "prüfe %d von %d weiteren Eingängen, je höchstens %.1f s Signalprüfung",
                    FALLBACK_SILENCE_SECONDS, original.name,
                    min(len(candidates), FALLBACK_MAX_INPUTS), len(candidates),
                    FALLBACK_PROBE_SECONDS)
        for device, name in candidates[:FALLBACK_MAX_INPUTS]:
            with take.lock:
                if not self._silent(take, original):
                    return
            probe = None
            adopted = False
            try:
                probe = self._open_input(take, device)
                deadline = time.monotonic() + FALLBACK_PROBE_SECONDS
                while not probe.signal.is_set():
                    with take.lock:
                        if not self._silent(take, original):
                            return
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    take.cancelled.wait(min(FALLBACK_POLL_SECONDS, remaining))
                with take.lock:
                    if not self._silent(take, original):
                        return
                    if probe.signal.is_set():
                        take.frames.extend(probe.buffer)
                        probe.buffer.clear()
                        take.source = probe
                        adopted = True
                if adopted:
                    log.warning("Mikrofon-Fallback: wechsle von %s auf %s (Eingang %d), "
                                "Signal erkannt; bisherige Aufnahme bleibt erhalten",
                                original.name, probe.name, device)
                    _close_input(original.stream)
                    return
                log.info("Mikrofon-Fallback: kein Signal bei %s (Eingang %d)", name, device)
            except Exception:
                log.exception("Mikrofon-Fallback: Eingang %d (%s) nicht nutzbar", device, name)
            finally:
                if probe is not None and not adopted:
                    _close_input(probe.stream)
        if not take.cancelled.is_set():
            log.warning("Mikrofon-Fallback: kein weiterer Eingang mit Signal gefunden; "
                        "%s bleibt aktiv. Mikrofon und Systemeinstellungen prüfen", original.name)

    def level(self):
        """Peak level of roughly the last 1.5 s, 0..32768 (0 when idle).
        Cheap enough to poll from a GUI timer; never touches the take."""
        with self.lock:
            take = self._take
        if take is None:
            return 0
        cutoff = time.monotonic() - 1.5
        with take.lock:
            source = take.source
            if source is None:
                return 0
            while source.peaks and source.peaks[0][0] < cutoff:
                source.peaks.popleft()
            return max((p for _, p in source.peaks), default=0)

    def detach(self):
        """Non-blocking: give up the current take (or None). Safe on the GUI thread."""
        with self.lock:
            take, self._take = self._take, None
            if take is not None:
                take.cancelled.set()
            return take

    @staticmethod
    def finish(take):
        """Close a detached take and return its audio, or None if it has none.
        Blocks for hundreds of ms on PipeWire close — call from a worker."""
        if take is None:
            return None
        take.cancelled.set()
        with take.lock:
            if take.finishing:
                return None
            take.finishing = True
            source = take.source
        if source is not None:
            _close_input(source.stream)
        with take.lock:
            take.closed = True
            frames = list(take.frames)
        if not frames:
            return None
        return np.concatenate(frames, axis=0)

    def stop(self):
        return self.finish(self.detach())


def to_wav_bytes(audio):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())
    buf.seek(0)
    return buf


FAILED_DIR = LOG_PATH.parent / "failed"
FAILED_KEEP = 3


TRANSCRIPT_DIR = Path.home() / "Documents" / "Transcripts"


def archive_transcript(text, when=None):
    """Save a successful transcription as its own markdown file, so no
    dictation is ever lost even if typing into the target failed. Filename
    carries the full recording timestamp (year-month-day_hour-min-sec).
    Never raises."""
    try:
        import time as _time
        TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = when or _time.strftime("%Y-%m-%d_%H-%M-%S")
        path = TRANSCRIPT_DIR / f"{stamp}.md"
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# {stamp}\n\n{text}\n")
        log.info("archived %d chars to %s", len(text or ""), path)
    except Exception:
        log.exception("could not archive transcript")


def keep_failed_audio(audio):
    """Save a recording that held sound but came back empty, so the failure
    can be replayed. Only the newest FAILED_KEEP files are kept."""
    try:
        import time
        FAILED_DIR.mkdir(parents=True, exist_ok=True)
        path = FAILED_DIR / time.strftime("%Y%m%d-%H%M%S.wav")
        path.write_bytes(to_wav_bytes(audio).getvalue())
        for old in sorted(FAILED_DIR.glob("*.wav"))[:-FAILED_KEEP]:
            old.unlink()
        log.info("kept failed recording as %s", path)
    except Exception:
        log.exception("could not keep failed recording")


def transcribe(audio, cfg):
    provider = cfg.get("provider", DEFAULT_PROVIDER)
    p = PROVIDERS.get(provider, PROVIDERS[DEFAULT_PROVIDER])
    if p.get("is_local"):
        import local_stt
        threads = int(cfg.get("local_stt_num_threads", local_stt.DEFAULT_THREADS))
        language = local_language(cfg)
        info = local_stt.model_info(language)
        log.info("local STT mode=%s model=%s revision=%s backend=%s provider=%s",
                 language, info["model_id"], info["revision"], info["backend"], info["provider"])
        return local_stt.get_recognizer(num_threads=threads, language=language).transcribe(audio)
    # HTTP providers
    key = cfg.get(p["key_field"], "")
    model = cfg.get("model") or p["default_model"]
    wav = to_wav_bytes(audio)
    files = {"file": ("audio.wav", wav, "audio/wav")}
    data = {"model": model, "response_format": "text"}
    headers = {"Authorization": f"Bearer {key}"}
    r = requests.post(provider_url(cfg, p), files=files, data=data, headers=headers, timeout=30)
    r.raise_for_status()
    return r.text.strip()


def test_api_key(api_key, provider=DEFAULT_PROVIDER, cfg=None):
    p = PROVIDERS.get(provider, PROVIDERS[DEFAULT_PROVIDER])
    if provider == "yorik":
        # A token is valid when Yorik lists the caller's tokens with it.
        base = ((cfg or {}).get("yorik_url") or DEFAULT_CONFIG["yorik_url"]).strip().rstrip("/")
        try:
            r = requests.get(base + "/api/tokens", headers={"Authorization": f"Bearer {api_key}"}, timeout=10)
            return r.status_code == 200
        except Exception:
            return False
    if p.get("is_local") or not p.get("models_url"):
        return False  # no key to test — caller should not have called this
    try:
        r = requests.get(
            p["models_url"],
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5,
        )
        return r.status_code == 200
    except Exception:
        return False
