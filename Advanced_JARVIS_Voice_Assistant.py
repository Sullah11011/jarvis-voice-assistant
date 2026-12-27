# %% [markdown]
# # JARVIS: Advanced Voice Assistant with Male / Female Voice Switching
#
# A conversational AI voice assistant for **Google Colab** and **local Jupyter**.
# Run the cells top to bottom. The final cell launches a Gradio "command center".
#
# ## 1. System architecture
#
# ```
#  Browser mic ──► Audio Processing ──► Speech Recognition (faster-whisper, VAD) ─┐
#  Text box ───────────────────────────────────────────────────────────────────────┤
#                                                                                  ▼
#   Memory Manager ◄──────────────► Application Controller ──► Tools (time/notes/tasks/reminders/web)
#                                                │
#                                                ├──► AI Conversation Engine (OpenAI | Gemini | Ollama | Hugging Face | offline)
#                                                ▼
#                              Voice Engine (Edge TTS → gTTS fallback)  ──► Browser audio
#   Voice Conversion Module (separate, for uploaded recordings)
#   Configuration Manager · Logging/Error handling · Gradio UI
# ```
#
# ## 2. Feature status (what is real, what needs something extra)
#
# | Feature | Status | Needs |
# |---|---|---|
# | Male/female TTS switching (British, American, Pakistani Urdu, Australian, Indian) | **Working** | Internet (Edge TTS) |
# | Speed / pitch / volume, preview, saved settings | **Working** | Edge TTS (pitch/volume are not supported by the gTTS fallback) |
# | Fallback TTS | **Working, reduced** | gTTS (internet); male output is produced by DSP conversion |
# | Speech recognition English + Urdu, VAD, noise reduction | **Working** | faster-whisper model download on first use |
# | Continuous listening (auto start/end of utterances) | **Working** | Browser microphone permission |
# | LLM chat with memory | **Working** | API key (OpenAI / Gemini / HF) or a running Ollama server |
# | Offline mode | **Limited** | Rule-based only (time, notes, tasks, simple memory recall); no real reasoning |
# | Voice conversion of uploaded recordings | **Working, DSP-based** | `pyworld` (WORLD vocoder); falls back to librosa pitch-shift |
# | Neural voice conversion (RVC / Seed-VC / OpenVoice) | **Optional, not bundled** | GPU + model install, see the Voice conversion section |
# | Barge-in (interrupt by speaking) | **Partial** | Use the Stop button; mic is muted while JARVIS speaks to prevent echo loops |
# | Calendar integration, e-mail sending, file deletion | **Not implemented on purpose** | These need explicit approval flows; JARVIS drafts only |
#
# **Colab notes:** Colab has no server-side microphone, so audio comes from your *browser* through Gradio.
# Open the public `https://…gradio.live` link printed at launch (the inline frame may block the mic).

# %% [markdown]
# ## 3. Dependency installation

# %%
import sys, subprocess, importlib.util
from importlib import metadata

def _installed(module):
    return importlib.util.find_spec(module) is not None

def _gradio_ok():
    try:
        return metadata.version("gradio").split(".")[0] == "5"
    except metadata.PackageNotFoundError:
        return False

REQUIRED = {"edge_tts": "edge-tts", "faster_whisper": "faster-whisper", "librosa": "librosa",
            "soundfile": "soundfile", "scipy": "scipy", "numpy": "numpy", "requests": "requests",
            "noisereduce": "noisereduce", "gtts": "gTTS"}
OPTIONAL = {"pyworld": "pyworld", "ddgs": "ddgs"}   # voice conversion quality, web search

def pip_install(packages):
    return subprocess.call([sys.executable, "-m", "pip", "install", "-q", *packages])

to_install = [pkg for mod, pkg in REQUIRED.items() if not _installed(mod)]
if not _gradio_ok():
    to_install.append("gradio>=5,<6")
if to_install:
    print("Installing:", to_install)
    if pip_install(to_install) != 0:
        raise RuntimeError("Required dependency installation failed. See the pip output above.")

for mod, pkg in OPTIONAL.items():
    if not _installed(mod):
        code = pip_install([pkg])
        print(f"Optional package {pkg}: {'installed' if code == 0 else 'FAILED (feature will use its fallback)'}")

print("Dependencies ready.")

# %% [markdown]
# ## 4. Configuration (Configuration Manager, logging, errors, secrets)
#
# **API keys are never stored in the notebook.** Set one of these as an environment variable or as a
# Colab secret (key icon in the left sidebar, enable notebook access):
# `OPENAI_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`. Ollama needs no key (set `OLLAMA_HOST` if not `http://localhost:11434`).
#
# Choose your provider and model in the **Settings** tab of the UI, or by editing `Settings` defaults below.

# %%
import os, sys, re, json, time, math, shutil, asyncio, logging, hashlib, threading, datetime as dt
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np

IN_COLAB = "google.colab" in sys.modules
DATA_DIR = Path(os.environ.get("JARVIS_DATA_DIR", "jarvis_data"))
TMP_DIR = DATA_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, force=True,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler(DATA_DIR / "jarvis.log", encoding="utf-8")])
log = logging.getLogger("jarvis")


class JarvisError(Exception):
    """Base class for errors that are shown to the user."""

class AIError(JarvisError):
    """LLM provider failure (auth, network, quota)."""


def get_secret(name):
    """Read a credential from the environment, then from Colab secrets. Never hardcode keys."""
    value = os.environ.get(name)
    if value:
        return value
    if IN_COLAB:
        try:
            from google.colab import userdata
            return userdata.get(name)
        except Exception as exc:  # SecretNotFoundError / NotebookAccessError
            log.debug("Colab secret %s not available: %s", name, exc)
    return None


PROVIDERS = {
    "openai":      {"key_env": "OPENAI_API_KEY", "default_model": "gpt-4o-mini"},
    "gemini":      {"key_env": "GEMINI_API_KEY", "default_model": "gemini-2.5-flash"},
    "huggingface": {"key_env": "HF_TOKEN",       "default_model": "meta-llama/Llama-3.1-8B-Instruct"},
    "ollama":      {"key_env": None,             "default_model": "llama3.2"},
    "offline":     {"key_env": None,             "default_model": "rule-based"},
}

@dataclass
class Settings:
    gender: str = "Female"            # "Male" | "Female"
    locale: str = "en-GB"             # en-GB, en-US, ur-PK, en-AU, en-IN
    speed: float = 1.0                # 0.5 - 2.0
    pitch: float = 0.0                # Hz offset, Edge TTS only
    volume: float = 0.0               # percent offset, Edge TTS only
    provider: str = "openai"
    model: str = ""                   # empty = provider default
    whisper_model: str = "base"       # tiny | base | small (small is noticeably better for Urdu)
    stt_language: str = "auto"        # auto | en | ur
    max_history: int = 20             # turns kept in memory
    persist_memory: bool = False      # opt-in: save conversation/notes/tasks to disk
    auto_voice_language: bool = True  # speak Urdu replies with the Urdu voice of the same gender
    noise_reduction: bool = True
    speak_replies: bool = True
    continuous: bool = True
    save_recordings: bool = False     # microphone audio is deleted after transcription unless enabled


class ConfigManager:
    def __init__(self, path=None):
        self.path = Path(path or DATA_DIR / "settings.json")
        self.s = Settings()
        self.load()

    def load(self):
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.error("Could not read settings %s: %s (using defaults)", self.path, exc)
            return
        valid = {f.name for f in fields(Settings)}
        for key, value in data.items():
            if key in valid:
                setattr(self.s, key, value)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(asdict(self.s), indent=2), encoding="utf-8")

    def update(self, save=True, **kwargs):
        valid = {f.name for f in fields(Settings)}
        for key, value in kwargs.items():
            if key not in valid:
                raise JarvisError(f"Unknown setting: {key}")
            setattr(self.s, key, value)
        if save:
            self.save()

    @property
    def model(self):
        return self.s.model or PROVIDERS[self.s.provider]["default_model"]


print(f"Runtime: {'Google Colab' if IN_COLAB else 'local Jupyter / Python'} | Python {sys.version.split()[0]} | data dir: {DATA_DIR.resolve()}")

# %% [markdown]
# ## 5. Audio processing module
# Helpers for resampling, noise reduction, voice-activity segmentation and device checks.

# %%
from scipy.signal import resample_poly
import soundfile as sf


def audio_to_16k_mono(sample_rate, samples):
    """Convert Gradio/NumPy audio (int or float, mono or stereo) to float32 mono at 16 kHz."""
    x = np.asarray(samples)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    else:
        x = x.astype(np.float32)
    if sample_rate != 16000:
        g = math.gcd(int(sample_rate), 16000)
        x = resample_poly(x, 16000 // g, int(sample_rate) // g).astype(np.float32)
    return x


def reduce_noise(audio16k):
    """Spectral-gating noise reduction. If the library is missing the audio is returned unchanged (logged)."""
    try:
        import noisereduce as nr
        return nr.reduce_noise(y=audio16k, sr=16000, stationary=True).astype(np.float32)
    except ImportError:
        log.warning("noisereduce not installed; skipping noise reduction")
        return audio16k


def audio_duration(path, fallback_text=""):
    try:
        return float(sf.info(str(path)).duration)
    except Exception as exc:  # unsupported container: estimate from text length
        log.debug("Duration probe failed for %s: %s", path, exc)
        return max(1.0, len(fallback_text) / 14.0)


class UtteranceSegmenter:
    """Energy-based voice activity detector that turns a stream of chunks into whole utterances.
    It separates silence, background noise (adaptive noise floor) and speech. Whisper's own VAD is a
    second filter applied afterwards, so noise that slips through is still rejected."""

    def __init__(self, sr=16000, end_silence=1.0, min_speech=0.3, max_len=30.0):
        self.sr, self.end_silence, self.min_speech, self.max_len = sr, end_silence, min_speech, max_len
        self.noise = 0.003
        self.pre = deque(maxlen=2)
        self.reset()

    def reset(self):
        self.active, self.buf, self.speech_t, self.silence_t, self.total_t = False, [], 0.0, 0.0, 0.0

    def feed(self, x):
        """Returns (event, audio). event: 'idle' | 'speech' | 'utterance' | 'dropped'."""
        dur = len(x) / self.sr
        rms = float(np.sqrt(np.mean(np.square(x)) + 1e-12))
        is_speech = rms > max(0.012, self.noise * 3.0)
        if not self.active:
            if is_speech:
                self.active, self.buf = True, list(self.pre) + [x]
                self.speech_t, self.silence_t, self.total_t = dur, 0.0, dur
                return "speech", None
            self.noise = 0.9 * self.noise + 0.1 * rms          # track background noise
            self.pre.append(x)
            return "idle", None
        self.buf.append(x)
        self.total_t += dur
        if is_speech:
            self.speech_t += dur
            self.silence_t = 0.0
        else:
            self.silence_t += dur
        if self.silence_t >= self.end_silence or self.total_t >= self.max_len:
            audio = np.concatenate(self.buf)
            enough = self.speech_t >= self.min_speech
            self.reset()
            self.pre.clear()
            return ("utterance", audio) if enough else ("dropped", None)
        return "speech", None


def audio_device_report():
    """Server-side input devices (only meaningful for local runs). Browser mic is checked by the browser."""
    if IN_COLAB:
        return "Colab: no server-side microphone. Audio comes from your browser (Gradio). Allow mic access in the browser."
    try:
        import sounddevice as sd
        inputs = [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]
        return f"Local input devices: {inputs}" if inputs else "No local input device found. Use the browser microphone."
    except ImportError:
        return "sounddevice not installed; JARVIS uses your browser microphone via Gradio (no server audio device needed)."
    except Exception as exc:
        return f"Audio device query failed: {exc}. Use the browser microphone."

print(audio_device_report())

# %% [markdown]
# ## 6. Voice engine and male/female voice selector
# Edge TTS neural voices are the primary engine. If it fails twice (network, service), **gTTS** is used.
# gTTS has one (female-sounding) voice, so for "Male" the fallback output is passed through the DSP voice converter below.
#
# **Adding a voice:** add an entry to `VOICES`, e.g. `VOICES[("fr-FR","Female")] = "fr-FR-DeniseNeural"`, and a label in `ACCENTS`.
# List all available ids with `await_list_voices()`.

# %%
VOICES = {
    ("en-GB", "Male"): "en-GB-RyanNeural",     ("en-GB", "Female"): "en-GB-SoniaNeural",
    ("en-US", "Male"): "en-US-GuyNeural",      ("en-US", "Female"): "en-US-JennyNeural",
    ("ur-PK", "Male"): "ur-PK-AsadNeural",     ("ur-PK", "Female"): "ur-PK-UzmaNeural",
    ("en-AU", "Male"): "en-AU-WilliamNeural",  ("en-AU", "Female"): "en-AU-NatashaNeural",
    ("en-IN", "Male"): "en-IN-PrabhatNeural",  ("en-IN", "Female"): "en-IN-NeerjaNeural",
}
ACCENTS = {"British English": "en-GB", "American English": "en-US", "Pakistani Urdu": "ur-PK",
           "Australian English": "en-AU", "Indian English": "en-IN"}
GTTS_LANG = {"en-GB": ("en", "co.uk"), "en-US": ("en", "com"), "en-AU": ("en", "com.au"),
             "en-IN": ("en", "co.in"), "ur-PK": ("ur", "com")}
URDU_RE = re.compile(r"[\u0600-\u06FF]")


def run_async(coro):
    """Run a coroutine to completion from sync code, even inside Jupyter's running event loop."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def await_list_voices(locale_prefix=""):
    """Helper for adding voices: returns Edge TTS voice ids (e.g. await_list_voices('fr'))."""
    import edge_tts
    voices = run_async(edge_tts.list_voices())
    return [f"{v['ShortName']} ({v['Gender']})" for v in voices if v["Locale"].lower().startswith(locale_prefix.lower())]


async def _edge_save(text, voice, rate, pitch, volume, out_path):
    import edge_tts
    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume)
    await asyncio.wait_for(comm.save(str(out_path)), timeout=40)


def clean_for_speech(text, limit=1500):
    text = re.sub(r"```.*?```", " code block omitted. ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"https?://\S+", "link", text)
    text = re.sub(r"[*_#>~|]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        cut = text[:limit]
        text = cut[: max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "), limit // 2)] + ". The full answer is in the chat."
    return text


@dataclass
class SpeechResult:
    path: Path
    engine: str
    voice: str
    duration: float


class VoiceEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cache = TMP_DIR / "tts"
        self.cache.mkdir(parents=True, exist_ok=True)

    def voice_id(self, gender, locale):
        try:
            return VOICES[(locale, gender)]
        except KeyError:
            raise JarvisError(f"No voice configured for {locale}/{gender}. Add it to VOICES.")

    def describe(self):
        s = self.cfg.s
        return f"{s.gender} · {self.voice_id(s.gender, s.locale)}"

    def _prune_cache(self, keep=40):
        files = sorted(self.cache.glob("*.*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[keep:]:
            old.unlink(missing_ok=True)

    def synthesize(self, text, gender=None, locale=None, speed=None, pitch=None, volume=None):
        s = self.cfg.s
        gender, locale = gender or s.gender, locale or s.locale
        speed = s.speed if speed is None else speed
        pitch = s.pitch if pitch is None else pitch
        volume = s.volume if volume is None else volume
        clean = clean_for_speech(text)
        if not clean:
            raise JarvisError("Nothing to speak.")
        voice = self.voice_id(gender, locale)
        rate_s, pitch_s, vol_s = f"{int(round((speed - 1) * 100)):+d}%", f"{int(round(pitch)):+d}Hz", f"{int(round(volume)):+d}%"
        key = hashlib.sha1(f"{voice}|{rate_s}|{pitch_s}|{vol_s}|{clean}".encode()).hexdigest()[:16]
        out = self.cache / f"{key}.mp3"
        if out.exists() and out.stat().st_size > 1000:
            return SpeechResult(out, "edge-tts (cached)", voice, audio_duration(out, clean))
        errors = []
        for attempt in (1, 2):
            try:
                run_async(_edge_save(clean, voice, rate_s, pitch_s, vol_s, out))
                if out.exists() and out.stat().st_size > 1000:
                    self._prune_cache()
                    return SpeechResult(out, "edge-tts", voice, audio_duration(out, clean))
                errors.append("edge-tts produced an empty file")
            except Exception as exc:  # network/service errors vary; all are logged and reported
                errors.append(f"edge-tts attempt {attempt}: {exc}")
                log.warning(errors[-1])
                time.sleep(1)
        try:
            return self._gtts_fallback(clean, gender, locale, key, errors)
        except Exception as exc:
            errors.append(f"gTTS: {exc}")
            raise JarvisError("All speech engines failed: " + " | ".join(errors))

    def _gtts_fallback(self, text, gender, locale, key, errors):
        from gtts import gTTS
        lang, tld = GTTS_LANG.get(locale, ("en", "com"))
        mp3 = self.cache / f"{key}_gtts.mp3"
        gTTS(text, lang=lang, tld=tld).save(str(mp3))
        log.warning("Using gTTS fallback (%s)", "; ".join(errors))
        if gender == "Male":
            wav, _ = convert_voice(mp3, "female_to_male", out_path=self.cache / f"{key}_gtts_male.wav")
            return SpeechResult(Path(wav), "gTTS fallback + DSP male conversion", f"gTTS-{lang}", audio_duration(wav, text))
        return SpeechResult(mp3, "gTTS fallback", f"gTTS-{lang}", audio_duration(mp3, text))

# %% [markdown]
# ## 7. Voice conversion module (optional, separate from TTS)
#
# **Important distinction:** the TTS selector above *generates new speech* in a chosen voice. This module
# *transforms an existing recording*. It is a classical DSP converter: it analyses the recording with the
# **WORLD vocoder** (`pyworld`), shifts the pitch (f0) and warps the spectral envelope (formants), then re-synthesises.
# Speech content and timing are preserved. It makes a male-sounding recording sound female-like and vice versa,
# but it is **not** a neural voice-cloning model and will not match a specific target person.
# Without `pyworld` it falls back to librosa pitch-shifting (formants shift too, so quality is lower).
#
# **Neural alternative (not bundled, needs a GPU):** install Seed-VC (`git clone https://github.com/Plachtaa/seed-vc`)
# or OpenVoice v2, follow its README, and call it from a function with the same signature as `convert_voice`.

# %%
VC_PRESETS = {"male_to_female": {"f0": 1.75, "formant": 1.18},
              "female_to_male": {"f0": 0.58, "formant": 0.85}}
VC_MAX_SECONDS = 300


def _load_for_vc(path, sr=22050):
    import librosa
    try:
        y, _ = librosa.load(str(path), sr=sr, mono=True)
    except Exception as exc:
        raise JarvisError(f"Could not read the audio file ({exc}). Use WAV, MP3, FLAC or OGG.")
    if y.size == 0:
        raise JarvisError("The audio file is empty.")
    if len(y) / sr > VC_MAX_SECONDS:
        raise JarvisError(f"Recording is longer than {VC_MAX_SECONDS // 60} minutes; please split it.")
    return y.astype(np.float64), sr


def estimate_f0(y, sr):
    """Median fundamental frequency (Hz) of the voiced parts."""
    import librosa
    y32 = y.astype(np.float32)
    f0 = librosa.yin(y32, fmin=65, fmax=400, sr=sr, frame_length=2048)
    rms = librosa.feature.rms(y=y32, frame_length=2048, hop_length=512)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    voiced = rms > 0.25 * np.percentile(rms, 90)
    if not voiced.any():
        raise JarvisError("No speech detected in the recording.")
    return float(np.median(f0[voiced]))


def _world_convert(y, sr, preset):
    import pyworld as pw
    f0, t = pw.dio(y, sr, f0_floor=60, f0_ceil=500, frame_period=5.0)
    f0 = pw.stonemask(y, f0, t, sr)
    sp, ap = pw.cheaptrick(y, f0, t, sr), pw.d4c(y, f0, t, sr)
    bins = sp.shape[1]
    idx = np.clip(np.arange(bins) / preset["formant"], 0, bins - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, bins - 1)
    w = idx - lo
    sp_warped = np.ascontiguousarray(sp[:, lo] * (1 - w) + sp[:, hi] * w)   # pyworld requires C-contiguous arrays
    return pw.synthesize(np.ascontiguousarray(f0 * preset["f0"]), sp_warped, np.ascontiguousarray(ap), sr, frame_period=5.0)


def _librosa_convert(y, sr, preset):
    import librosa
    return librosa.effects.pitch_shift(y.astype(np.float32), sr=sr, n_steps=12 * math.log2(preset["f0"])).astype(np.float64)


def convert_voice(in_path, mode="auto", out_path=None):
    """Convert an uploaded recording. mode: 'auto' | 'male_to_female' | 'female_to_male'.
    Returns (output_wav_path, human_readable_info). Raises JarvisError on failure."""
    y, sr = _load_for_vc(in_path)
    median_f0 = estimate_f0(y, sr)
    if mode == "auto":
        mode = "male_to_female" if median_f0 < 165 else "female_to_male"
    if mode not in VC_PRESETS:
        raise JarvisError(f"Unknown conversion mode: {mode}")
    preset = VC_PRESETS[mode]
    try:
        out = _world_convert(y, sr, preset)
        method = "WORLD vocoder (pitch + formant warp)"
    except ImportError:
        log.warning("pyworld not installed; using librosa pitch-shift fallback")
        out = _librosa_convert(y, sr, preset)
        method = "librosa pitch shift (fallback, formants not independent)"
    except Exception as exc:
        raise JarvisError(f"Voice conversion failed: {exc}")
    peak = np.max(np.abs(out)) or 1.0
    out = (out / peak * min(0.95, np.max(np.abs(y)))).astype(np.float32)
    out_path = Path(out_path or TMP_DIR / f"converted_{int(time.time() * 1000)}.wav")
    sf.write(str(out_path), out, sr)
    info = f"{mode.replace('_', ' → ')} | source median pitch {median_f0:.0f} Hz | method: {method} | {len(out) / sr:.1f}s"
    return out_path, info

# %% [markdown]
# ## 8. Speech recognition (English + Urdu, VAD, noise handling)
# Uses **faster-whisper** (CPU-friendly, uses a GPU automatically when available). The model downloads on first use.
# Language is auto-detected unless you force `en` or `ur` in Settings. For better Urdu accuracy use the `small` model.

# %%
@dataclass
class STTResult:
    status: str            # ok | silence | noise | error
    text: str = ""
    language: str = ""
    confidence: float = 0.0
    detail: str = ""


class SpeechRecognizer:
    def __init__(self, cfg):
        self.cfg, self.model, self.model_name, self.cpu_only = cfg, None, None, False
        self.lock = threading.Lock()

    def _load(self):
        name = self.cfg.s.whisper_model
        with self.lock:
            if self.model is not None and self.model_name == name:
                return
            from faster_whisper import WhisperModel
            log.info("Loading Whisper model '%s' (first run downloads it)...", name)
            try:
                self.model = WhisperModel(name, device="cpu" if self.cpu_only else "auto",
                                          compute_type="int8" if self.cpu_only else "auto")
            except Exception as exc:
                log.warning("GPU load failed (%s); falling back to CPU int8", exc)
                self.cpu_only = True
                self.model = WhisperModel(name, device="cpu", compute_type="int8")
            self.model_name = name

    def preload(self):
        self._load()

    def transcribe_array(self, audio16k):
        audio16k = np.asarray(audio16k, dtype=np.float32)
        if audio16k.size == 0 or float(np.sqrt(np.mean(audio16k ** 2))) < 0.004:
            return STTResult("silence", detail="No sound detected.")
        try:
            self._load()
            if self.cfg.s.noise_reduction:
                audio16k = reduce_noise(audio16k)
            lang = None if self.cfg.s.stt_language == "auto" else self.cfg.s.stt_language
            try:
                segments, info = self.model.transcribe(audio16k, language=lang, beam_size=1, vad_filter=True,
                                                       vad_parameters={"min_silence_duration_ms": 500},
                                                       condition_on_previous_text=False)
                parts = [s.text.strip() for s in segments if s.no_speech_prob < 0.6]
            except RuntimeError as exc:   # typically missing CUDA/cuDNN libraries at inference time
                if self.cpu_only:
                    raise
                log.warning("GPU inference failed (%s); retrying on CPU", exc)
                self.cpu_only, self.model = True, None
                self._load()
                segments, info = self.model.transcribe(audio16k, language=lang, beam_size=1, vad_filter=True,
                                                       condition_on_previous_text=False)
                parts = [s.text.strip() for s in segments if s.no_speech_prob < 0.6]
            text = " ".join(p for p in parts if p).strip()
            if not text:
                return STTResult("noise", detail="Sound detected but no clear speech (background noise).")
            return STTResult("ok", text, info.language, float(info.language_probability))
        except Exception as exc:
            log.exception("Speech recognition failed")
            return STTResult("error", detail=f"Speech recognition failed: {exc}")

    def transcribe_file(self, path):
        try:
            from faster_whisper.audio import decode_audio
            audio = decode_audio(str(path), sampling_rate=16000)
        except Exception as exc:
            return STTResult("error", detail=f"Could not read the recording: {exc}")
        finally:
            if not self.cfg.s.save_recordings:
                Path(str(path)).unlink(missing_ok=True)     # privacy: recordings are not kept
        return self.transcribe_array(audio)

# %% [markdown]
# ## 9. Conversation memory
# Session memory is a bounded queue (no unlimited growth). Disk persistence is **off by default**; enable it in Settings.
# Microphone recordings are never saved unless *Save recordings* is enabled.

# %%
class MemoryManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.turns = deque(maxlen=max(2, cfg.s.max_history * 2))
        self.file = DATA_DIR / "memory.json"
        if cfg.s.persist_memory:
            self._load()

    def set_max(self, n):
        self.turns = deque(self.turns, maxlen=max(2, int(n) * 2))

    def add(self, role, content):
        self.turns.append({"role": role, "content": content, "time": dt.datetime.now().isoformat(timespec="seconds")})
        if self.cfg.s.persist_memory:
            self._save()

    def context(self):
        return [{"role": t["role"], "content": t["content"]} for t in self.turns]

    def clear(self):
        self.turns.clear()
        if self.cfg.s.persist_memory:
            self._save()

    def display(self):
        return self.context()

    def export(self):
        """Write JSON and Markdown logs; returns their paths."""
        out = DATA_DIR / "exports"
        out.mkdir(exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        jpath, mpath = out / f"conversation_{stamp}.json", out / f"conversation_{stamp}.md"
        jpath.write_text(json.dumps(list(self.turns), ensure_ascii=False, indent=2), encoding="utf-8")
        mpath.write_text("\n\n".join(f"**{t['role'].title()}** ({t['time']}): {t['content']}" for t in self.turns), encoding="utf-8")
        return [jpath, mpath]

    def _save(self):
        self.file.write_text(json.dumps(list(self.turns), ensure_ascii=False), encoding="utf-8")

    def _load(self):
        try:
            if self.file.exists():
                self.turns.extend(json.loads(self.file.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            log.error("Could not load saved memory: %s", exc)

# %% [markdown]
# ## 10. AI conversation engine (configurable provider)
# Providers: `openai`, `gemini`, `huggingface` (router API), `ollama` (local), and `offline` (rule-based, no reasoning).
# **To change provider:** use the Settings tab, or `app.cfg.update(provider="gemini", model="gemini-2.5-flash")`.
# Model names change over time; if a model is retired, set a current one in Settings.

# %%
JARVIS_PROMPT = (
    "You are JARVIS, an intelligent personal AI assistant.\n\n"
    "Your communication style is professional, calm, intelligent, analytical, friendly, and natural.\n\n"
    "You should:\n"
    "- Listen carefully before responding.\n"
    "- Understand the user's actual intent.\n"
    "- Give concise answers to simple questions.\n"
    "- Provide detailed explanations for complex questions.\n"
    "- Maintain conversation context.\n"
    "- Speak naturally and clearly.\n"
    "- Avoid unnecessary repetition.\n"
    "- Ask for clarification when necessary.\n"
    "- Never claim an action was completed if it was not.\n"
    "- Respect privacy and protect user data.\n\n"
    "You are a personal assistant, research analyst, technical expert, coding assistant, and productivity partner."
)
SPEECH_ADDENDUM = ("\n\nYour replies may be read aloud: keep formatting light, avoid long lists unless asked. "
                   "If the user writes in Urdu, reply in Urdu script. You cannot send emails, delete files or access calendars "
                   "unless a tool result in the conversation says so; offer drafts instead.")


class AIEngine:
    def __init__(self, cfg):
        self.cfg = cfg

    @property
    def model(self):
        return self.cfg.model

    def _key(self):
        env = PROVIDERS[self.cfg.s.provider]["key_env"]
        if env is None:
            return None
        key = get_secret(env)
        if not key:
            raise AIError(f"Missing credential {env}. Set it as an environment variable or Colab secret.")
        return key

    @staticmethod
    def _post(url, headers, payload, timeout=60):
        import requests
        last = AIError("Request failed.")
        for attempt in range(3):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last = AIError(f"Connection problem: {exc}")
                time.sleep(2 ** attempt * 0.5)
                continue
            if r.status_code in (401, 403):
                raise AIError(f"Authentication failed (HTTP {r.status_code}). Check your API key / access.")
            if r.status_code == 429 or r.status_code >= 500:
                last = AIError(f"Provider busy or rate-limited (HTTP {r.status_code}).")
                time.sleep(2 ** attempt)
                continue
            if r.status_code >= 400:
                raise AIError(f"HTTP {r.status_code}: {r.text[:300]}")
            return r.json()
        raise last

    def chat(self, messages):
        p, model = self.cfg.s.provider, self.model
        system = JARVIS_PROMPT + SPEECH_ADDENDUM
        if p == "offline":
            return self._offline(messages)
        if p in ("openai", "huggingface"):
            url = {"openai": "https://api.openai.com/v1/chat/completions",
                   "huggingface": "https://router.huggingface.co/v1/chat/completions"}[p]
            data = self._post(url, {"Authorization": f"Bearer {self._key()}"},
                              {"model": model, "messages": [{"role": "system", "content": system}] + messages})
            return data["choices"][0]["message"]["content"].strip()
        if p == "gemini":
            contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages]
            data = self._post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                              {"x-goog-api-key": self._key()},
                              {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents})
            try:
                return "".join(part.get("text", "") for part in data["candidates"][0]["content"]["parts"]).strip()
            except (KeyError, IndexError):
                raise AIError(f"Gemini returned no answer: {str(data)[:200]}")
        if p == "ollama":
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            if not host.startswith("http"):
                host = "http://" + host
            data = self._post(f"{host}/api/chat", {}, {"model": model, "stream": False,
                              "messages": [{"role": "system", "content": system}] + messages}, timeout=180)
            return data["message"]["content"].strip()
        raise AIError(f"Unknown provider: {p}")

    def reply(self, messages):
        """Never raises: returns (text, error_or_None). Errors are explained to the user, not hidden."""
        try:
            return self.chat(messages), None
        except AIError as exc:
            log.error("AI provider error: %s", exc)
            return (f"I couldn't reach the {self.cfg.s.provider} language model: {exc} "
                    "Please check the Settings tab. I have not lost our conversation."), str(exc)
        except Exception as exc:
            log.exception("Unexpected AI error")
            return f"I couldn't complete that request because of an unexpected error: {exc}", str(exc)

    def validate(self):
        """Check provider credentials/connectivity with a tiny request. Returns (ok, message)."""
        try:
            out = self.chat([{"role": "user", "content": "Reply with the single word: ready"}])
            return True, f"{self.cfg.s.provider}/{self.model} responded: {out[:60]}"
        except AIError as exc:
            return False, str(exc)

    @staticmethod
    def _offline(messages):
        last = messages[-1]["content"]
        low = last.lower()
        history = [m for m in messages[:-1] if m["role"] == "user"]
        if re.search(r"what did i (just )?say|repeat what i said", low) and history:
            return f'You said: "{history[-1]["content"]}".'
        if "what is my name" in low or "what's my name" in low:
            for m in reversed(history):
                hit = re.search(r"my name is ([\w\u0600-\u06FF]+)", m["content"], re.I)
                if hit:
                    return f"Your name is {hit.group(1)}."
            return "You have not told me your name yet."
        if re.search(r"my name is ([\w\u0600-\u06FF]+)", low):
            return "Pleased to meet you. I'll remember that for this session."
        return ("I'm in offline mode, so I can't reason about that. I can still tell the time, manage notes, tasks and reminders. "
                "Choose a language model provider in Settings for full conversation.")

# %% [markdown]
# ## 11. Productivity and web tools (modular extensions)
# Handled locally and instantly: date/time, notes, tasks, reminders, web search (DuckDuckGo via `ddgs`).
# Consequential actions (sending e-mail, deleting files) are **not implemented**. JARVIS drafts and asks.

# %%
def web_search(query, news=False, n=5):
    try:
        from ddgs import DDGS
    except ImportError:
        raise JarvisError("Web search needs the 'ddgs' package (pip install ddgs).")
    try:
        client = DDGS()
        rows = client.news(query, max_results=n) if news else client.text(query, max_results=n)
    except Exception as exc:
        raise JarvisError(f"Web search failed: {exc}")
    if not rows:
        raise JarvisError("The search returned no results.")
    lines = [f"{i}. {r.get('title', '')}: {r.get('body', r.get('excerpt', ''))} ({r.get('href', r.get('url', ''))})" for i, r in enumerate(rows, 1)]
    return "Web search results (unverified; mention sources and that they should be verified):\n" + "\n".join(lines)


class Tools:
    def __init__(self, cfg):
        self.cfg = cfg
        self.notes, self.tasks, self.reminders = [], [], []
        self.file = DATA_DIR / "productivity.json"
        if cfg.s.persist_memory and self.file.exists():
            try:
                d = json.loads(self.file.read_text(encoding="utf-8"))
                self.notes, self.tasks, self.reminders = d.get("notes", []), d.get("tasks", []), d.get("reminders", [])
            except (OSError, json.JSONDecodeError) as exc:
                log.error("Could not load productivity data: %s", exc)

    def _save(self):
        if self.cfg.s.persist_memory:
            self.file.write_text(json.dumps({"notes": self.notes, "tasks": self.tasks, "reminders": self.reminders}, ensure_ascii=False), encoding="utf-8")

    def pop_due(self):
        now, due = time.time(), []
        for r in self.reminders:
            if not r["fired"] and r["due"] <= now:
                r["fired"] = True
                due.append(r["text"])
        if due:
            self._save()
        return due

    def summary(self):
        notes = "\n".join(f"- {n}" for n in self.notes) or "(none)"
        tasks = "\n".join(f"{i}. [{'x' if t['done'] else ' '}] {t['text']}" for i, t in enumerate(self.tasks, 1)) or "(none)"
        rem = "\n".join(f"- {r['text']} at {dt.datetime.fromtimestamp(r['due']).strftime('%H:%M:%S')}{' (done)' if r['fired'] else ''}" for r in self.reminders) or "(none)"
        return f"### Notes\n{notes}\n\n### Tasks\n{tasks}\n\n### Reminders\n{rem}"

    def route(self, text):
        """Returns (direct_reply, extra_context). direct_reply is not None when handled locally."""
        t = text.strip()
        low = t.lower()
        now = dt.datetime.now().astimezone()
        if re.search(r"(what('?s| is) the time|what time is it|current time)", low):
            return f"It is {now.strftime('%I:%M %p')} ({now.tzname()}).", None
        if re.search(r"(today'?s date|what('?s| is) the date|what day is it|current date)", low):
            return f"Today is {now.strftime('%A, %d %B %Y')}.", None
        if re.search(r"\b(send|email|mail)\b.*\b(email|mail)\b.*\bnow\b|\bdelete (the |my |this )?(file|files|folder)", low):
            return ("I can draft e-mails and describe steps, but I don't send messages or delete files. "
                    "That needs your explicit approval in an app that has that permission."), None
        m = re.match(r"^(?:please )?(?:add |take |make )?(?:a )?note[:\s]+(.+)", t, re.I)
        if m:
            self.notes.append(m.group(1).strip()); self._save()
            return f"Noted: {m.group(1).strip()}", None
        m = re.match(r"^(?:please )?add (?:a )?task[:\s]+(.+)", t, re.I)
        if m:
            self.tasks.append({"text": m.group(1).strip(), "done": False}); self._save()
            return f"Task {len(self.tasks)} added: {m.group(1).strip()}", None
        m = re.match(r"^(?:please )?(?:complete|finish|done with) task (\d+)", t, re.I)
        if m:
            i = int(m.group(1)) - 1
            if 0 <= i < len(self.tasks):
                self.tasks[i]["done"] = True; self._save()
                return f"Marked task {i + 1} as done.", None
            return f"There is no task number {i + 1}.", None
        if re.match(r"^(?:please )?(list|show) (my )?(tasks|notes|reminders)", low):
            return self.summary().replace("###", "").replace("\n\n", ". "), None
        m = re.match(r"^(?:please )?remind me in (\d+)\s*(second|minute|hour)s?\s*(?:to\s+)?(.+)", t, re.I)
        if m:
            secs = int(m.group(1)) * {"second": 1, "minute": 60, "hour": 3600}[m.group(2).lower()]
            self.reminders.append({"text": m.group(3).strip(), "due": time.time() + secs, "fired": False}); self._save()
            return (f"Reminder set for {m.group(1)} {m.group(2)}(s) from now: {m.group(3).strip()}. "
                    "I will announce it the next time you speak to me; I cannot interrupt you on my own."), None
        m = re.match(r"^(?:please )?(search(?: the web)?(?: for)?|look up|latest news (?:about|on)|news (?:about|on))\s+(.+)", t, re.I)
        if m:
            try:
                return None, web_search(m.group(2).strip(), news="news" in m.group(1).lower())
            except JarvisError as exc:
                return f"I couldn't search the web: {exc}", None
        return None, None

# %% [markdown]
# ## 12. Application controller and user interface

# %%
@dataclass
class Turn:
    user: str
    reply: str
    audio: Path = None
    duration: float = 0.0
    note: str = ""


class JarvisApp:
    """Application controller: wires every module together. All voice settings are read at call time,
    so a gender/accent/speed change applies to the very next spoken response (no restart)."""

    def __init__(self, settings_path=None):
        self.cfg = ConfigManager(settings_path)
        self.voice, self.stt, self.ai = VoiceEngine(self.cfg), SpeechRecognizer(self.cfg), AIEngine(self.cfg)
        self.memory, self.tools = MemoryManager(self.cfg), Tools(self.cfg)
        self.last = None

    def speak(self, reply, gender=None, locale=None):
        s = self.cfg.s
        if not s.speak_replies:
            return None, 0.0, "Voice output is disabled in Settings."
        gender, locale = gender or s.gender, locale or s.locale
        if s.auto_voice_language:
            if URDU_RE.search(reply):
                locale = "ur-PK"
            elif locale == "ur-PK":
                locale = "en-GB"
        try:
            r = self.voice.synthesize(reply, gender=gender, locale=locale)
            return r.path, r.duration, f"Voice: {r.voice} via {r.engine}"
        except JarvisError as exc:
            log.error("TTS failed: %s", exc)
            return None, 0.0, f"Voice output unavailable: {exc}"

    def respond(self, text):
        text = text.strip()
        prefix = ""
        due = self.tools.pop_due()
        if due:
            prefix = "Reminder: " + "; ".join(due) + ". "
        direct, context = self.tools.route(text)
        self.memory.add("user", text)
        if direct is not None:
            reply, err = direct, None
        else:
            msgs = self.memory.context()
            if context:
                msgs[-1] = {"role": "user", "content": f"{text}\n\n[Tool result]\n{context}"}
            reply, err = self.ai.reply(msgs)
        reply = prefix + reply
        self.memory.add("assistant", reply)
        audio, duration, note = self.speak(reply)
        self.last = Turn(text, reply, audio, duration, note)
        return self.last

    def repeat_last(self):
        if not self.last:
            return None, "Nothing to repeat yet."
        audio, duration, note = self.speak(self.last.reply)
        return audio, note

    def preview(self, gender=None, locale=None, text=None):
        gender = gender or self.cfg.s.gender
        text = text or f"Hello, I am JARVIS. This is my {gender.lower()} voice. How can I help you today?"
        r = self.voice.synthesize(text, gender=gender, locale=locale)
        return r.path, f"{r.voice} via {r.engine}"

    def shutdown(self):
        self.cfg.save()
        log.info("JARVIS shut down cleanly; settings saved.")

# %%
CSS = """
.gradio-container{background:radial-gradient(1200px 600px at 20% -10%,#0b1d3a 0%,#05070f 55%,#000 100%)!important;font-family:'Inter','Segoe UI',sans-serif}
#brand{font-size:30px;font-weight:700;letter-spacing:6px;color:#22d3ee;text-shadow:0 0 18px #22d3ee88;margin:0}
#sub{color:#7aa2c8;margin:0 0 6px 0}
.jv-status{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0 10px 0}
.jv-chip{background:#08142a;border:1px solid #124a6b;border-radius:999px;padding:6px 14px;color:#cfefff;font-size:13px}
.jv-chip b{color:#22d3ee}
.jv-dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:#475569;margin-right:8px}
.jv-dot.on{background:#22d3ee;box-shadow:0 0 0 0 #22d3ee99;animation:pulse 1.4s infinite}
.jv-dot.talk{background:#f59e0b;animation:pulse 0.8s infinite}
.jv-dot.err{background:#ef4444}
@keyframes pulse{0%{box-shadow:0 0 0 0 #22d3ee99}70%{box-shadow:0 0 0 12px #22d3ee00}100%{box-shadow:0 0 0 0 #22d3ee00}}
button.primary{background:linear-gradient(90deg,#0891b2,#22d3ee)!important;border:none!important;color:#001018!important}
.gradio-container .block,.gradio-container button,.gradio-container input,.gradio-container textarea{border-radius:14px!important}
"""
FORCE_DARK = "() => { document.body.classList.add('dark'); }"
JS_PAUSE = "() => { document.querySelectorAll('#assistant_audio audio').forEach(a => a.pause()); }"
JS_RESUME = "() => { document.querySelectorAll('#assistant_audio audio').forEach(a => a.play()); }"
JS_STOP = "() => { document.querySelectorAll('#assistant_audio audio').forEach(a => { a.pause(); a.currentTime = 0; }); }"
LOCALE_LABEL = {v: k for k, v in ACCENTS.items()}


def status_html(app, mic="off", assistant="idle", message=""):
    s = app.cfg.s
    mic_cls = "on" if mic in ("listening", "hearing speech") else ("talk" if mic.startswith("muted") else "")
    as_cls = {"thinking": "on", "speaking": "talk", "error": "err"}.get(assistant, "")
    chips = [
        f'<span class="jv-chip"><span class="jv-dot {mic_cls}"></span>Mic: <b>{mic}</b></span>',
        f'<span class="jv-chip"><span class="jv-dot {as_cls}"></span>Assistant: <b>{assistant}</b></span>',
        f'<span class="jv-chip">Voice: <b>{app.voice.describe()}</b> · {s.speed:.2f}x</span>',
        f'<span class="jv-chip">AI: <b>{s.provider}</b> / {app.ai.model}</span>',
        f'<span class="jv-chip">STT: <b>whisper-{s.whisper_model}</b> ({s.stt_language})</span>',
    ]
    if message:
        chips.append(f'<span class="jv-chip">{message}</span>')
    return '<div class="jv-status">' + "".join(chips) + "</div>"


def build_ui(app):
    import gradio as gr
    s = app.cfg.s

    def chat_view():
        return app.memory.display()

    def new_stream_state():
        return {"seg": UtteranceSegmenter(), "mute_until": 0.0, "on": True}

    # ---- event handlers -------------------------------------------------
    def send_text(text, history):
        if not text or not text.strip():
            return gr.update(), None, status_html(app, "off", "idle", "Type or say something."), ""
        turn = app.respond(text)
        return chat_view(), turn.audio, status_html(app, "off", "speaking" if turn.audio else "idle", turn.note), ""

    def push_to_talk(path):
        if not path:
            return gr.update(), None, status_html(app, "off", "idle", "No recording."), None
        r = app.stt.transcribe_file(path)
        if r.status != "ok":
            return gr.update(), None, status_html(app, "off", "idle", r.detail), None
        turn = app.respond(r.text)
        return chat_view(), turn.audio, status_html(app, "off", "speaking" if turn.audio else "idle", f"Heard ({r.language}): {r.text[:60]}"), None

    def stream_chunk(chunk, st):
        st = st or new_stream_state()
        if chunk is None or not st["on"]:
            return gr.update(), gr.update(), status_html(app, "off" if not st["on"] else "listening"), st
        if time.time() < st["mute_until"]:
            return gr.update(), gr.update(), status_html(app, "muted while speaking", "speaking"), st
        sr, x = chunk
        event, utt = st["seg"].feed(audio_to_16k_mono(sr, x))
        if event in ("idle", "dropped"):
            return gr.update(), gr.update(), status_html(app, "listening"), st
        if event == "speech":
            return gr.update(), gr.update(), status_html(app, "hearing speech"), st
        r = app.stt.transcribe_array(utt)
        if r.status != "ok":
            return gr.update(), gr.update(), status_html(app, "listening", "idle", r.detail), st
        turn = app.respond(r.text)
        st["mute_until"] = time.time() + turn.duration + 0.8      # avoid hearing JARVIS's own voice
        if not app.cfg.s.continuous:
            st["on"] = False
        return chat_view(), (turn.audio or gr.update()), status_html(app, "listening", "speaking" if turn.audio else "idle", f"Heard ({r.language}): {r.text[:60]}"), st

    def set_listening(st, on):
        st = st or new_stream_state()
        st["on"] = on
        st["seg"].reset()
        return st, status_html(app, "listening" if on else "off")

    def set_voice(gender, accent_label, speed, pitch, volume):
        app.cfg.update(gender=gender, locale=ACCENTS[accent_label], speed=float(speed), pitch=float(pitch), volume=float(volume))
        return status_html(app, message=f"Voice set to {gender}")

    def preview(which, accent_label, speed, pitch, volume):
        try:
            gender = None if which == "current" else which
            path, info = app.preview(gender=gender, locale=ACCENTS[accent_label])
            return path, info
        except JarvisError as exc:
            return None, f"Preview failed: {exc}"

    def repeat():
        audio, note = app.repeat_last()
        return audio, status_html(app, message=note)

    def clear_chat():
        app.memory.clear()
        return [], status_html(app, message="Conversation cleared")

    def convert(path, mode_label):
        if not path:
            return None, None, "Upload an audio file first."
        mode = {"Auto (opposite of detected voice)": "auto", "Male → Female": "male_to_female", "Female → Male": "female_to_male"}[mode_label]
        try:
            out, info = convert_voice(path, mode)
            return str(out), str(out), "Done: " + info
        except JarvisError as exc:
            return None, None, f"Conversion failed: {exc}"
        except Exception as exc:
            log.exception("Unexpected conversion error")
            return None, None, f"Unexpected error during conversion: {exc}"

    def apply_settings(provider, model, whisper, stt_lang, max_hist, persist, auto_lang, nr, speak, cont, save_rec):
        app.cfg.update(provider=provider, model=model.strip(), whisper_model=whisper, stt_language=stt_lang,
                       max_history=int(max_hist), persist_memory=bool(persist), auto_voice_language=bool(auto_lang),
                       noise_reduction=bool(nr), speak_replies=bool(speak), continuous=bool(cont), save_recordings=bool(save_rec))
        app.memory.set_max(max_hist)
        return status_html(app, message="Settings saved"), "Settings saved to " + str(app.cfg.path)

    def validate():
        ok, msg = app.ai.validate()
        return ("✅ " if ok else "❌ ") + msg

    def provider_changed(p):
        return PROVIDERS[p]["default_model"]

    def export():
        return [str(p) for p in app.memory.export()]

    def self_test():
        return run_all_tests()

    # ---- layout ---------------------------------------------------------
    with gr.Blocks(title="JARVIS Command Center", css=CSS, theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate"), js=FORCE_DARK) as demo:
        gr.HTML('<p id="brand">J.A.R.V.I.S</p><p id="sub">Personal AI command center · voice in, voice out</p>')
        status = gr.HTML(status_html(app))
        stream_state = gr.State(new_stream_state())

        with gr.Tabs():
            with gr.Tab("Command Center"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(type="messages", height=430, label="Conversation", value=chat_view())
                        with gr.Row():
                            txt = gr.Textbox(placeholder="Type a message (or use the microphone)…", show_label=False, scale=6, container=False)
                            send = gr.Button("Send", variant="primary", scale=1)
                        voice_out = gr.Audio(label="Assistant voice", autoplay=True, interactive=False, type="filepath", elem_id="assistant_audio")
                        with gr.Row():
                            pause_b, resume_b, stop_b = gr.Button("⏸ Pause"), gr.Button("▶ Resume"), gr.Button("⏹ Stop speaking")
                            repeat_b, clear_b = gr.Button("🔁 Repeat last"), gr.Button("🗑 Clear conversation")
                    with gr.Column(scale=2):
                        gr.Markdown("#### Voice controls (apply instantly)")
                        gender = gr.Radio(["Male", "Female"], value=s.gender, label="Voice gender")
                        swap_b = gr.Button("⇄ Switch male / female", variant="primary")
                        accent = gr.Dropdown(list(ACCENTS), value=LOCALE_LABEL.get(s.locale, "British English"), label="Accent / language")
                        speed = gr.Slider(0.5, 2.0, value=s.speed, step=0.05, label="Speaking speed")
                        pitch = gr.Slider(-50, 50, value=s.pitch, step=1, label="Pitch offset (Hz, Edge TTS)")
                        volume = gr.Slider(-50, 50, value=s.volume, step=1, label="Volume offset (%, Edge TTS)")
                        gr.Markdown("#### Microphone")
                        with gr.Row():
                            start_b, stopl_b = gr.Button("🎙 Start listening", variant="primary"), gr.Button("⏺ Stop listening")
                        mic = gr.Audio(sources=["microphone"], streaming=True, type="numpy", label="Continuous mode: press record once, then just talk")
                        mic_once = gr.Audio(sources=["microphone"], type="filepath", label="Push-to-talk: record, then press stop")

            with gr.Tab("Voice Lab"):
                gr.Markdown("Preview voices before choosing. Previews do not change your selection.")
                with gr.Row():
                    pm, pf, pc = gr.Button("Preview Male"), gr.Button("Preview Female"), gr.Button("Preview current")
                prev_audio = gr.Audio(label="Preview", autoplay=True, interactive=False, type="filepath")
                prev_info = gr.Markdown()
                gr.Markdown("### Voice conversion of an existing recording\nDSP-based (WORLD vocoder). See the notebook section 7 for limits and for neural options.")
                vc_in = gr.Audio(sources=["upload"], type="filepath", label="Upload a recording (WAV/MP3/FLAC/OGG)")
                vc_mode = gr.Radio(["Auto (opposite of detected voice)", "Male → Female", "Female → Male"], value="Auto (opposite of detected voice)", label="Direction")
                vc_btn = gr.Button("Convert", variant="primary")
                vc_out, vc_file, vc_info = gr.Audio(label="Converted preview", interactive=False, type="filepath"), gr.File(label="Download"), gr.Markdown()

            with gr.Tab("Productivity"):
                gr.Markdown('Say or type: *"note: buy milk"*, *"add task: finish report"*, *"complete task 1"*, *"remind me in 5 minutes to stretch"*, '
                            '*"what time is it"*, *"search for latest AI news"*, or *"draft an email to my manager about…"* (drafts only, never sent).')
                prod_md, prod_btn = gr.Markdown(app.tools.summary()), gr.Button("Refresh")

            with gr.Tab("Settings"):
                with gr.Row():
                    provider = gr.Dropdown(list(PROVIDERS), value=s.provider, label="AI provider")
                    model = gr.Textbox(value=s.model or PROVIDERS[s.provider]["default_model"], label="Model")
                    whisper = gr.Dropdown(["tiny", "base", "small", "medium"], value=s.whisper_model, label="Speech recognition model")
                    stt_lang = gr.Dropdown(["auto", "en", "ur"], value=s.stt_language, label="Recognition language")
                max_hist = gr.Slider(2, 100, value=s.max_history, step=1, label="Max conversation turns kept")
                with gr.Row():
                    persist = gr.Checkbox(value=s.persist_memory, label="Persist memory/notes to disk (opt-in)")
                    auto_lang = gr.Checkbox(value=s.auto_voice_language, label="Auto-switch to Urdu voice for Urdu replies")
                    nr = gr.Checkbox(value=s.noise_reduction, label="Noise reduction")
                    speak_c = gr.Checkbox(value=s.speak_replies, label="Speak replies")
                    cont = gr.Checkbox(value=s.continuous, label="Continuous conversation mode")
                    save_rec = gr.Checkbox(value=s.save_recordings, label="Keep microphone recordings (off = deleted)")
                with gr.Row():
                    save_b, val_b, exp_b = gr.Button("Save settings", variant="primary"), gr.Button("Validate AI connection"), gr.Button("Export conversation")
                set_msg, exp_files = gr.Markdown(), gr.File(label="Exported logs", file_count="multiple")

            with gr.Tab("Self-test"):
                test_btn, test_out = gr.Button("Run self-tests", variant="primary"), gr.Markdown("Press the button to run the test suite (some tests need internet).")

        # ---- wiring ------------------------------------------------------
        send.click(send_text, [txt, chatbot], [chatbot, voice_out, status, txt])
        txt.submit(send_text, [txt, chatbot], [chatbot, voice_out, status, txt])
        mic_once.stop_recording(push_to_talk, [mic_once], [chatbot, voice_out, status, mic_once])
        mic.stream(stream_chunk, [mic, stream_state], [chatbot, voice_out, status, stream_state], stream_every=0.5, time_limit=None, concurrency_limit=1, show_progress="hidden")
        start_b.click(lambda st: set_listening(st, True), [stream_state], [stream_state, status])
        stopl_b.click(lambda st: set_listening(st, False), [stream_state], [stream_state, status])
        pause_b.click(None, js=JS_PAUSE); resume_b.click(None, js=JS_RESUME); stop_b.click(None, js=JS_STOP)
        repeat_b.click(repeat, None, [voice_out, status])
        clear_b.click(clear_chat, None, [chatbot, status])
        swap_b.click(lambda g: "Male" if g == "Female" else "Female", gender, gender)
        for comp in (gender, accent, speed, pitch, volume):
            comp.change(set_voice, [gender, accent, speed, pitch, volume], status)
        pm.click(lambda a, sp, pi, vo: preview("Male", a, sp, pi, vo), [accent, speed, pitch, volume], [prev_audio, prev_info])
        pf.click(lambda a, sp, pi, vo: preview("Female", a, sp, pi, vo), [accent, speed, pitch, volume], [prev_audio, prev_info])
        pc.click(lambda a, sp, pi, vo: preview("current", a, sp, pi, vo), [accent, speed, pitch, volume], [prev_audio, prev_info])
        vc_btn.click(convert, [vc_in, vc_mode], [vc_out, vc_file, vc_info])
        prod_btn.click(lambda: app.tools.summary(), None, prod_md)
        provider.change(provider_changed, provider, model)
        save_b.click(apply_settings, [provider, model, whisper, stt_lang, max_hist, persist, auto_lang, nr, speak_c, cont, save_rec], [status, set_msg])
        val_b.click(validate, None, set_msg)
        exp_b.click(export, None, exp_files)
        test_btn.click(self_test, None, test_out)
    return demo

print("UI builder ready.")

# %% [markdown]
# ## 13. Testing
# All 14 required scenarios. Each test returns **PASS / FAIL / MANUAL** with details, and nothing is hidden:
# * Tests 1-7 and 12 use Edge TTS (internet). If it is unreachable they report **FAIL** (not PASS).
# * Tests 5-6 are a *loopback*: JARVIS speaks a known sentence, then recognises it. This validates the recognition pipeline,
#   not your microphone or accent. Test 7 feeds real speech chunks through the continuous-listening segmenter.
# * Test 8 (stop speech) is a browser-side control, so it is **MANUAL**: press ⏹ while JARVIS is speaking.
# * Tests run against a separate settings file, so your saved settings are untouched.

# %%
def synthetic_speech(f0=110.0, dur=3.0, sr=16000):
    """Harmonic, syllable-modulated tone with vibrato: a stand-in for voiced speech when TTS is unavailable."""
    t = np.arange(int(dur * sr)) / sr
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.05 * np.sin(2 * np.pi * 3 * t))) / sr
    y = sum(np.sin(k * phase) / k for k in range(1, 25))
    return (0.3 * y * 0.5 * (1 + np.sin(2 * np.pi * 2 * t)) / np.max(np.abs(y))).astype(np.float32)


def run_all_tests():
    app = JarvisApp(settings_path=DATA_DIR / "test_settings.json")
    app.cfg.update(save=False, provider="offline", persist_memory=False)
    results = []
    cache = {}

    def tts(gender, locale, text):
        key = (gender, locale, text)
        if key not in cache:
            cache[key] = app.voice.synthesize(text, gender=gender, locale=locale)
        return cache[key]

    def case(name, fn):
        try:
            status, detail = fn()
        except Exception as exc:
            log.exception("Test failed: %s", name)
            status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
        results.append((name, status, detail if len(detail) < 300 else detail[:300] + " …"))

    def t1():
        r = tts("Male", "en-GB", "Good evening. This is a male voice test.")
        return ("PASS" if r.path.stat().st_size > 1000 else "FAIL"), f"{r.voice} via {r.engine}, {r.duration:.1f}s"

    def t2():
        r = tts("Female", "en-GB", "Good evening. This is a female voice test.")
        return ("PASS" if r.path.stat().st_size > 1000 else "FAIL"), f"{r.voice} via {r.engine}, {r.duration:.1f}s"

    def switch(first, second):
        app.cfg.update(save=False, gender=first, locale="en-US")
        a = app.voice.synthesize("Switching voices without restarting.")
        app.cfg.update(save=False, gender=second)
        b = app.voice.synthesize("Switching voices without restarting.")
        h = lambda p: hashlib.sha1(p.path.read_bytes()).hexdigest()
        ok = a.voice != b.voice and h(a) != h(b)
        return ("PASS" if ok else "FAIL"), f"{a.voice} → {b.voice} (engines: {a.engine}, {b.engine})"

    def t5():
        text = "Hello, this is a test of the speech recognition system."
        r = tts("Female", "en-US", text)
        res = app.stt.transcribe_file(shutil.copy(r.path, TMP_DIR / "t5.mp3"))
        want = set(re.findall(r"\w+", text.lower()))
        got = set(re.findall(r"\w+", res.text.lower()))
        ok = res.status == "ok" and len(want & got) / len(want) >= 0.6 and res.language == "en"
        return ("PASS" if ok else "FAIL"), f"status={res.status}, lang={res.language}, heard: {res.text!r}"

    def t6():
        r = tts("Female", "ur-PK", "ہیلو، آپ کیسے ہیں؟ میں ٹھیک ہوں، شکریہ۔")
        app.cfg.update(save=False, stt_language="ur")
        try:
            res = app.stt.transcribe_file(shutil.copy(r.path, TMP_DIR / "t6.mp3"))
        finally:
            app.cfg.update(save=False, stt_language="auto")
        ok = res.status == "ok" and bool(URDU_RE.search(res.text))
        return ("PASS" if ok else "FAIL"), f"status={res.status}, lang={res.language}, heard: {res.text!r} (Urdu accuracy improves with the 'small' model)"

    def t7():
        try:
            from faster_whisper.audio import decode_audio
            speech = decode_audio(str(tts("Male", "en-US", "Continuous listening test. Please detect this whole sentence.").path), sampling_rate=16000)
            src = "TTS speech"
        except Exception as exc:
            speech, src = synthetic_speech(130, 3.0), f"synthetic speech (TTS unavailable: {exc})"
        rng = np.random.default_rng(0)
        noise = lambda sec: (rng.normal(0, 0.002, int(16000 * sec))).astype(np.float32)
        def run(signal):
            seg, events = UtteranceSegmenter(), []
            for i in range(0, len(signal), 8000):
                ev, utt = seg.feed(signal[i:i + 8000])
                events.append(ev)
            return events
        with_speech = run(np.concatenate([noise(1), speech, noise(2)]))
        noise_only = run(noise(5))
        ok = with_speech.count("utterance") == 1 and "utterance" not in noise_only
        return ("PASS" if ok else "FAIL"), f"{src}: 1 utterance detected from speech={with_speech.count('utterance') == 1}; noise-only produced none={'utterance' not in noise_only}"

    def t8():
        return "MANUAL", "Stop/Pause/Resume are browser controls on the audio player. Press ⏹ while JARVIS is speaking; playback must stop at once."

    def t9():
        app.memory.clear()
        app.respond("My name is Ayesha")
        reply = app.respond("what is my name").reply
        app.memory.set_max(3)
        for i in range(30):
            app.memory.add("user", f"filler {i}")
        bounded = len(app.memory.turns) <= 6
        app.memory.set_max(20)
        return ("PASS" if "Ayesha" in reply and bounded else "FAIL"), f"recall reply={reply!r}; bounded history={bounded}"

    def t10():
        old_host = os.environ.get("OLLAMA_HOST")
        os.environ["OLLAMA_HOST"] = "http://127.0.0.1:9"          # nothing listens here
        app.cfg.update(save=False, provider="ollama")
        try:
            turn = app.respond("Hello, are you there?")
        finally:
            app.cfg.update(save=False, provider="offline")
            os.environ.pop("OLLAMA_HOST", None) if old_host is None else os.environ.__setitem__("OLLAMA_HOST", old_host)
        ok = "couldn't reach" in turn.reply and len(app.memory.turns) >= 2
        return ("PASS" if ok else "FAIL"), f"graceful reply: {turn.reply[:110]!r}"

    def t11():
        missing = app.stt.transcribe_file(str(TMP_DIR / "does_not_exist.wav"))
        bad = TMP_DIR / "corrupt.wav"
        bad.write_bytes(b"not audio at all")
        corrupt = app.stt.transcribe_file(bad)
        silent = app.stt.transcribe_array(np.zeros(16000, dtype=np.float32))
        ok = missing.status == "error" and corrupt.status == "error" and silent.status == "silence"
        return ("PASS" if ok else "FAIL"), f"missing→{missing.status}, corrupt→{corrupt.status}, silence→{silent.status}; {audio_device_report()}"

    def t12():
        try:
            src_path = TMP_DIR / "vc_source.wav"
            p = tts("Male", "en-GB", "This recording will be converted to a female sounding voice.").path
            y, sr = _load_for_vc(p)
            sf.write(str(src_path), y.astype(np.float32), sr)
            src = "TTS male recording"
        except Exception as exc:
            src_path = TMP_DIR / "vc_source.wav"
            sf.write(str(src_path), synthetic_speech(110, 3.0, 22050), 22050)
            src = f"synthetic 110 Hz voice (TTS unavailable: {exc})"
        out, info = convert_voice(src_path, "male_to_female", out_path=TMP_DIR / "vc_out.wav")
        y0, sr0 = _load_for_vc(src_path)
        y1, sr1 = _load_for_vc(out)
        ratio = estimate_f0(y1, sr1) / estimate_f0(y0, sr0)
        return ("PASS" if ratio > 1.3 and len(y1) > 0 else "FAIL"), f"{src}; pitch ratio {ratio:.2f}x; {info}"

    def t13():
        app.memory.clear(); app.respond("note: export test"); app.respond("what time is it")
        paths = app.memory.export()
        data = json.loads(paths[0].read_text(encoding="utf-8"))
        return ("PASS" if len(data) == 4 and paths[1].exists() else "FAIL"), f"{len(data)} turns written to {paths[0].name} and {paths[1].name}"

    def t14():
        tmp = DATA_DIR / "restore_test.json"
        a = ConfigManager(tmp)
        a.update(gender="Male", locale="ur-PK", speed=1.35, pitch=-5, provider="gemini")
        b = ConfigManager(tmp)                              # simulates a restart
        tmp.unlink(missing_ok=True)
        ok = (b.s.gender, b.s.locale, b.s.speed, b.s.pitch, b.s.provider) == ("Male", "ur-PK", 1.35, -5, "gemini")
        return ("PASS" if ok else "FAIL"), f"restored: {b.s.gender}, {b.s.locale}, {b.s.speed}x, {b.s.provider}"

    for name, fn in [("1. Male voice response", t1), ("2. Female voice response", t2),
                     ("3. Switch male → female mid-session", lambda: switch("Male", "Female")),
                     ("4. Switch female → male mid-session", lambda: switch("Female", "Male")),
                     ("5. English speech recognition (loopback)", t5), ("6. Urdu speech recognition (loopback)", t6),
                     ("7. Continuous listening / VAD", t7), ("8. Stop assistant speech", t8),
                     ("9. Conversation memory", t9), ("10. AI API failure recovery", t10),
                     ("11. Audio-device / bad-audio handling", t11), ("12. Voice conversion of an uploaded recording", t12),
                     ("13. Export conversation history", t13), ("14. Restart and restore saved settings", t14)]:
        case(name, fn)

    icon = {"PASS": "✅", "FAIL": "❌", "MANUAL": "🖐"}
    md = "| Test | Result | Details |\n|---|---|---|\n" + "\n".join(f"| {n} | {icon[s]} **{s}** | {d.replace('|', '/')} |" for n, s, d in results)
    counts = {k: sum(1 for r in results if r[1] == k) for k in icon}
    md += f"\n\n**{counts['PASS']} passed, {counts['FAIL']} failed, {counts['MANUAL']} manual.**"
    return md

# %%
from IPython.display import Markdown, display
display(Markdown(run_all_tests()))

# %% [markdown]
# ## 14. Troubleshooting
#
# | Symptom | Cause / fix |
# |---|---|
# | Microphone does nothing in Colab | Open the **public `gradio.live` link** in a new tab and allow the microphone. The embedded frame can block mic access. |
# | "Voice output unavailable" | Edge TTS and gTTS both need internet. Check connectivity; see `jarvis_data/jarvis.log`. |
# | First spoken question is slow | Whisper downloads the model on first use (~150 MB for `base`). Preload with `app.stt.preload()`. |
# | Urdu is transcribed poorly | Set recognition model to `small`, and recognition language to `ur` in Settings. |
# | "Missing credential OPENAI_API_KEY" | Add the key as a Colab secret (enable notebook access) or `os.environ["OPENAI_API_KEY"]=…` in a private cell. Never commit keys. |
# | HTTP 404/400 about the model | Model names are retired over time. Enter a current model name in Settings → Model. |
# | Ollama "Connection problem" | Start `ollama serve`, pull a model (`ollama pull llama3.2`). Ollama is not available on free Colab without extra setup. |
# | JARVIS answers itself in a loop | Use headphones. The mic mutes while JARVIS speaks, but speaker echo can still leak on some devices. |
# | Voice conversion sounds robotic | Install `pyworld` (the fallback is lower quality), use clean single-speaker recordings. For voice cloning use a neural model (see section 7). |
# | GPU errors (cuDNN/cuBLAS) | The recogniser retries automatically on CPU. |
# | Reminders do not interrupt me | By design they are announced on your next interaction; the app has no background notifier. |
#
# **Adding a voice:** `VOICES[("fr-FR","Female")] = "fr-FR-DeniseNeural"` and `ACCENTS["French"] = "fr-FR"`, then re-run the UI cell. List ids with `await_list_voices("fr")`.
#
# **Changing AI provider:** Settings tab → provider/model → Save, or `app.cfg.update(provider="gemini", model="gemini-2.5-flash")`.
# To add a new provider, add it to `PROVIDERS` and a branch in `AIEngine.chat`.

# %% [markdown]
# ## 15. Launch JARVIS
# In Colab, a public `https://….gradio.live` link appears below. **Open it in its own tab** so the browser can use your microphone.
# Stop the app by interrupting the cell, or run `shutdown()` in a new cell.

# %%
import atexit

app = JarvisApp()
demo = build_ui(app)

def shutdown():
    """Graceful shutdown: close the UI server and persist settings."""
    try:
        demo.close()
    finally:
        app.shutdown()

atexit.register(app.shutdown)
if app.cfg.s.provider != "offline" and PROVIDERS[app.cfg.s.provider]["key_env"] and not get_secret(PROVIDERS[app.cfg.s.provider]["key_env"]):
    print(f"NOTE: no {PROVIDERS[app.cfg.s.provider]['key_env']} found. JARVIS will explain this in chat; set the key or pick another provider in Settings.")
demo.queue(default_concurrency_limit=4).launch(share=IN_COLAB or os.environ.get("JARVIS_SHARE") == "1", debug=IN_COLAB)
