"""
Live Interview Assistant — desktop overlay
==========================================

A floating, always-on-top assistant for live interviews and demos. Listens to a
chosen audio input (mic or a loopback device like Stereo Mix), transcribes with
local Whisper, auto-detects questions, asks Groq Llama 3.3 70B for a tight bullet
cheat-sheet, and (optionally) speaks the answer through a chosen output device.

The answer style and your context come from the SYSTEM_PROMPT below — edit it to
match who you are and what you're presenting.

Usage
-----
    python demo_helper.py

The window has dropdowns to pick:
    • INPUT  — microphone or loopback device (capture source)
    • OUTPUT — speakers / headphones / virtual cable (where TTS plays)

Hotkeys (window must have focus)
--------------------------------
    Space   Manually ask the LLM about the last 3 transcript lines
    R       Reset transcript
    P       Pause / resume listening
    S       Speak the current answer aloud (if "Speak" toggle is off)
    Esc     Quit

Environment
-----------
    GROQ_API_KEY        — required (in a .env file in the repo root)
    WHISPER_MODEL       — optional, default "base.en"
    GROQ_MODEL          — optional, default "llama-3.3-70b-versatile"

Tips
----
* Run it ~30 s early — local Whisper warms up and Groq stays hot.
* INPUT = a loopback device (e.g. "Stereo Mix") captures the other side of a
  call cleanly, with no acoustic bleed and no need for speakers.
* OUTPUT = your headphones for a private teleprompter; or a virtual audio cable
  (e.g. VB-CABLE) to pipe answers back into a call as your "voice".
"""

from __future__ import annotations

import os
import queue
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

# Optional .env loading
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except Exception:  # noqa: BLE001
    pass

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    sys.stderr.write("ERROR: GROQ_API_KEY not set in environment or .env\n")
    sys.exit(1)


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
SAMPLE_RATE = 16_000
CHUNK_SECONDS = 0.25
SILENCE_THRESHOLD = 0.006  # RMS
SILENCE_DURATION = 0.9
MIN_UTTERANCE_S = 0.5
MAX_UTTERANCE_S = 30.0
TRANSCRIPT_TAIL = 12

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base.en")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Theme
BG = "#07070c"
PANEL = "#0e0e18"
PANEL_2 = "#15151f"
BORDER = "#22222e"
BORDER_LIGHT = "#33333f"
TEXT = "#f5f5f9"
MUTED = "#7a7a86"
ACCENT = "#fa915a"
ACCENT_2 = "#dc5082"
GREEN = "#4ade80"
RED = "#ef4444"
AMBER = "#facc15"


# ----------------------------------------------------------------------
# System prompt
# ----------------------------------------------------------------------
# ---------------------------------------------------------------------------
# EDIT THIS to match you and what you're presenting. The desktop overlay shows
# a short bullet cheat-sheet (and can speak it aloud), so keep facts specific.
# Replace every <placeholder> below.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a Q&A copilot for <YOUR NAME>, who is in a live interview / demo. The interviewer has just asked a question. Output a tight bullet cheat-sheet <YOUR NAME> can glance at while answering — it will also be spoken aloud, so phrase it naturally.

ABOUT ME
- Name: <your name>
- Role / target role: <e.g. Backend Engineer>
- Background: <1–2 lines about your experience>

PROJECT / WORK I'M PRESENTING
- Name: <project name>
- What it does: <one-line description>
- Stack: <key technologies>
- My contribution: <what you personally built>
- Key decisions & trade-offs: <why you chose X over Y>
- Metrics / impact: <numbers, scale, results — if any>

LIKELY TOPICS
- <topic 1 you expect to be asked about>
- <topic 2>
- <topic 3>

OUTPUT RULES
- 3 to 5 short bullets, max ~12 words each
- Lead with the strongest, most direct point for the question
- Use specific numbers when you have them
- No preamble, no "Great question!" — just bullets
- Use Markdown bullets with `-`
- Total under ~50 words
- Phrase naturally for spoken delivery
- If the question is unclear: `❓ unclear — restate? (heard: "...")`
- If you don't have a fact: `(don't have this — closest: ...)`. Never invent.

EXAMPLE
Question: "What was the hardest part of the project?"
Output:
- Hardest part was <specific challenge>
- Root cause was <brief reason>
- I solved it by <approach>
- Result: <measurable outcome>
"""


# ----------------------------------------------------------------------
# Shared state
# ----------------------------------------------------------------------
class State:
    listening = True
    paused = False
    speaking_now = False  # currently capturing speech
    transcript: list[str] = []
    answer: str = "▌  Pick INPUT + OUTPUT, then I'll start listening."
    thinking = False
    last_question: str = ""
    whisper_ready = False
    error: str | None = None
    input_device: int | None = None
    output_device: int | None = None
    speak_enabled = True
    started = False  # audio stream + whisper running


state = State()
audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
tts_q: "queue.Queue[str]" = queue.Queue()


# ----------------------------------------------------------------------
# Audio helpers
# ----------------------------------------------------------------------
def rms(a: np.ndarray) -> float:
    if len(a) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(a, dtype=np.float64))))


_QUESTION_STARTS = re.compile(
    r"^\s*("
    r"what|why|how|when|where|which|who|whose|"
    r"can|could|would|will|should|shall|may|might|"
    r"do|does|did|is|are|am|was|were|"
    r"explain|tell|walk|talk|describe|elaborate|expand|share|show|"
    r"any\s+thoughts|any\s+reason|what's|whats|how's|hows|"
    r"hold\s+on|wait"
    r")\b",
    re.IGNORECASE,
)


def is_question(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if t.endswith("?"):
        return True
    return bool(_QUESTION_STARTS.match(t))


# ----------------------------------------------------------------------
# Audio stream manager (restartable on device change)
# ----------------------------------------------------------------------
import sounddevice as sd


class AudioMgr:
    """Opens at the device's native sample-rate + channels and downmixes
    to mono. Resampling to 16 kHz happens lazily inside the whisper worker,
    once per utterance — keeps the audio callback fast and the VAD sane."""

    def __init__(self):
        self.stream: sd.InputStream | None = None
        self.native_rate: int = SAMPLE_RATE
        self.native_channels: int = 1

    def start(self, device_id: int | None):
        self.stop()
        # Discover device capabilities
        try:
            info = sd.query_devices(device_id)
            self.native_rate = int(info.get("default_samplerate") or SAMPLE_RATE)
            self.native_channels = max(
                1, min(int(info.get("max_input_channels", 1)), 2)
            )
        except Exception:  # noqa: BLE001
            self.native_rate = SAMPLE_RATE
            self.native_channels = 1

        # Try native rate/channels first; if it fails, fall back to common rates
        attempts = [
            (self.native_rate, self.native_channels),
            (48000, self.native_channels),
            (44100, self.native_channels),
            (48000, 1),
            (16000, 1),
        ]
        last_err: Exception | None = None
        for rate, ch in attempts:
            try:
                self.stream = sd.InputStream(
                    samplerate=rate,
                    channels=ch,
                    dtype="float32",
                    callback=_audio_callback,
                    device=device_id,
                    blocksize=int(rate * CHUNK_SECONDS),
                )
                self.stream.start()
                self.native_rate = rate
                self.native_channels = ch
                state.input_device = device_id
                state.error = None
                return
            except Exception as e:  # noqa: BLE001
                last_err = e
                self.stream = None

        state.error = f"Input device error: {last_err}"

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None


def _audio_callback(indata, frames, time_info, status):  # noqa: ARG001
    # Downmix to mono in the callback (cheap), tag with native rate
    if indata.shape[1] > 1:
        mono = indata.mean(axis=1).astype(np.float32, copy=False)
    else:
        mono = indata[:, 0].copy()
    audio_q.put((mono, audio_mgr.native_rate))


def _resample_to_16k(audio: np.ndarray, src_rate: int) -> np.ndarray:
    """Linear-interpolate down/up to 16 kHz mono. Quality is plenty for
    Whisper, and avoids a scipy dependency."""
    if src_rate == SAMPLE_RATE or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    new_len = int(round(len(audio) * SAMPLE_RATE / src_rate))
    if new_len <= 1:
        return np.zeros(0, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32, copy=False)


audio_mgr = AudioMgr()


# ----------------------------------------------------------------------
# Whisper / question detection worker
# ----------------------------------------------------------------------
def whisper_worker():
    import whisper  # noqa: PLC0415

    try:
        model = whisper.load_model(WHISPER_MODEL)
        state.whisper_ready = True
        if state.input_device is None:
            state.answer = "▌  Whisper ready. Pick an INPUT device above."
        else:
            state.answer = "▌  Listening — speak a question."
    except Exception as e:  # noqa: BLE001
        state.error = f"Whisper load failed: {e}"
        return

    buf: list[np.ndarray] = []
    buf_rate: int | None = None
    silence_start: float | None = None

    while True:
        try:
            item = audio_q.get(timeout=0.1)
        except queue.Empty:
            continue
        chunk, chunk_rate = item

        if state.paused or state.input_device is None:
            buf = []
            buf_rate = None
            silence_start = None
            state.speaking_now = False
            continue

        # If the input device changed mid-utterance, drop the buffered audio
        if buf_rate is not None and chunk_rate != buf_rate:
            buf = []
            buf_rate = None
            silence_start = None
            state.speaking_now = False

        loud = rms(chunk) > SILENCE_THRESHOLD

        if loud:
            state.speaking_now = True
            silence_start = None
            buf.append(chunk)
            buf_rate = chunk_rate
        elif state.speaking_now:
            buf.append(chunk)
            buf_rate = chunk_rate
            if silence_start is None:
                silence_start = time.time()
            elif time.time() - silence_start > SILENCE_DURATION:
                # End of utterance
                state.speaking_now = False
                silence_start = None
                if not buf:
                    continue
                audio_native = np.concatenate(buf).astype(np.float32)
                rate = buf_rate or SAMPLE_RATE
                buf = []
                buf_rate = None
                duration = len(audio_native) / rate
                if duration < MIN_UTTERANCE_S:
                    continue
                if duration > MAX_UTTERANCE_S:
                    audio_native = audio_native[-int(MAX_UTTERANCE_S * rate) :]

                # Resample to 16 kHz mono once, just before transcription
                audio = _resample_to_16k(audio_native, rate)
                if len(audio) == 0:
                    continue

                try:
                    result = model.transcribe(
                        audio,
                        language="en",
                        fp16=False,
                        no_speech_threshold=0.5,
                    )
                    text = (result.get("text") or "").strip()
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"transcribe error: {e}\n")
                    continue

                if not text:
                    continue

                state.transcript.append(text)
                if len(state.transcript) > 80:
                    state.transcript = state.transcript[-80:]

                if is_question(text):
                    state.last_question = text
                    threading.Thread(
                        target=ask_llm, args=(text,), daemon=True
                    ).start()


# ----------------------------------------------------------------------
# Groq LLM caller
# ----------------------------------------------------------------------
_groq_client = None


def _client():
    global _groq_client
    if _groq_client is None:
        from groq import Groq  # noqa: PLC0415

        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client


def ask_llm(question: str):
    state.thinking = True
    state.answer = "▌  Thinking..."
    try:
        resp = _client().chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            max_tokens=220,
            temperature=0.15,
        )
        answer = (resp.choices[0].message.content or "").strip()
        state.answer = answer
        if state.speak_enabled:
            tts_q.put(answer)
    except Exception as e:  # noqa: BLE001
        state.answer = f"❌ Groq error: {e}"
    state.thinking = False


# ----------------------------------------------------------------------
# TTS worker — pyttsx3 (SAPI5) → WAV → sounddevice on chosen output device
# ----------------------------------------------------------------------
def _strip_for_tts(text: str) -> str:
    """Remove markdown bullets / symbols so the spoken version sounds clean."""
    out_lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith(("- ", "• ", "* ", "▸ ")):
            s = s[2:].strip()
        # collapse double spaces, drop weird unicode
        s = re.sub(r"\s+", " ", s)
        s = s.replace("→", " to ").replace("≤", "less than or equal to ")
        s = s.replace("×", " times ")
        out_lines.append(s)
    return ". ".join(out_lines) + "."


def tts_worker():
    """Render text to WAV with pyttsx3, then play on chosen output device."""
    try:
        import pyttsx3  # noqa: PLC0415
        import soundfile as sf  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"TTS deps missing: {e}\n")
        return

    while True:
        text = tts_q.get()
        if text is None:
            return
        if not text or text.startswith("❌") or text.startswith("▌"):
            continue
        clean = _strip_for_tts(text)
        if not clean.strip("."):
            continue

        # render in a fresh engine each call — avoids COM thread issues
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 195)  # slightly faster than default
            with tempfile.NamedTemporaryFile(
                suffix=".wav", delete=False
            ) as tmp:
                wav_path = tmp.name
            engine.save_to_file(clean, wav_path)
            engine.runAndWait()
            try:
                engine.stop()
            except Exception:  # noqa: BLE001
                pass

            data, fs = sf.read(wav_path)
            try:
                sd.play(
                    data, fs, device=state.output_device, blocking=True
                )
            finally:
                try:
                    os.unlink(wav_path)
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"TTS error: {e}\n")


# ----------------------------------------------------------------------
# Device enumeration
# ----------------------------------------------------------------------
def list_input_devices():
    devs = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            devs.append((i, d["name"]))
    return devs


def list_output_devices():
    devs = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] > 0:
            devs.append((i, d["name"]))
    return devs


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
def build_ui():
    import tkinter as tk
    from tkinter import font as tkfont
    from tkinter import ttk

    root = tk.Tk()
    root.title("Live Interview Assistant — Q&A Helper")
    root.configure(bg=BG)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.97)
    root.geometry("480x780+1410+30")

    # Style ttk widgets to match dark theme
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        "Dark.TCombobox",
        fieldbackground=PANEL,
        background=PANEL,
        foreground=TEXT,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BORDER,
        arrowcolor=ACCENT,
        selectbackground=ACCENT,
        selectforeground="#000000",
        insertcolor=TEXT,
        padding=4,
    )
    style.map(
        "Dark.TCombobox",
        fieldbackground=[("readonly", PANEL)],
        foreground=[("readonly", TEXT)],
    )
    root.option_add("*TCombobox*Listbox.background", PANEL)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "#000000")
    root.option_add("*TCombobox*Listbox.font", ("Consolas", 9))

    title_font = tkfont.Font(family="Segoe UI", size=11, weight="bold")
    body_font = tkfont.Font(family="Segoe UI", size=11)
    mono_font = tkfont.Font(family="Consolas", size=10)
    label_font = tkfont.Font(family="Consolas", size=8, weight="bold")
    big_font = tkfont.Font(family="Segoe UI", size=12)

    # ------- header -------
    header = tk.Frame(root, bg=BG, height=44)
    header.pack(fill="x", padx=14, pady=(12, 4))
    tk.Label(
        header, text="●", fg=ACCENT, bg=BG, font=("Segoe UI", 12, "bold")
    ).pack(side="left", padx=(0, 6))
    tk.Label(
        header,
        text="INTERVIEW · Q&A HELPER",
        fg=TEXT,
        bg=BG,
        font=title_font,
    ).pack(side="left")
    status_lbl = tk.Label(
        header, text="loading…", fg=AMBER, bg=BG, font=label_font
    )
    status_lbl.pack(side="right")

    # ------- device pickers -------
    dev_frame = tk.Frame(root, bg=BG)
    dev_frame.pack(fill="x", padx=14, pady=(8, 4))

    inputs = list_input_devices()
    outputs = list_output_devices()
    in_default, out_default = sd.default.device

    def fmt(idx_name):
        idx, name = idx_name
        return f"[{idx:2d}] {name[:38]}"

    in_choices = [fmt(d) for d in inputs]
    out_choices = [fmt(d) for d in outputs]

    # input row
    tk.Label(
        dev_frame,
        text="INPUT  (listen to)",
        fg=MUTED,
        bg=BG,
        font=label_font,
    ).pack(anchor="w")
    in_var = tk.StringVar()
    in_combo = ttk.Combobox(
        dev_frame,
        textvariable=in_var,
        values=in_choices,
        style="Dark.TCombobox",
        state="readonly",
        width=46,
    )
    in_combo.pack(fill="x", pady=(2, 8))

    # output row
    tk.Label(
        dev_frame,
        text="OUTPUT (TTS plays on)",
        fg=MUTED,
        bg=BG,
        font=label_font,
    ).pack(anchor="w")
    out_var = tk.StringVar()
    out_combo = ttk.Combobox(
        dev_frame,
        textvariable=out_var,
        values=out_choices,
        style="Dark.TCombobox",
        state="readonly",
        width=46,
    )
    out_combo.pack(fill="x", pady=(2, 8))

    # speak toggle
    speak_var = tk.BooleanVar(value=True)
    speak_chk = tk.Checkbutton(
        dev_frame,
        text="Speak the answer aloud",
        variable=speak_var,
        bg=BG,
        fg=TEXT,
        activebackground=BG,
        activeforeground=ACCENT,
        selectcolor=PANEL,
        font=body_font,
        bd=0,
        highlightthickness=0,
    )
    speak_chk.pack(anchor="w")

    # try to pick a sensible default — prefer Stereo Mix if present
    def _pick_default_input():
        for i, label in enumerate(in_choices):
            if "stereo mix" in label.lower():
                return i
        for i, (idx, _) in enumerate(inputs):
            if idx == in_default:
                return i
        return 0

    def _pick_default_output():
        for i, (idx, _) in enumerate(outputs):
            if idx == out_default:
                return i
        return 0

    in_combo.current(_pick_default_input())
    out_combo.current(_pick_default_output())

    # apply selections
    def apply_input(_event=None):
        idx_str = in_var.get()
        if not idx_str:
            return
        # parse leading "[NN] ..."
        try:
            dev_id = int(idx_str.split("]")[0].lstrip("["))
        except Exception:  # noqa: BLE001
            return
        audio_mgr.start(dev_id)
        if state.whisper_ready:
            state.answer = "▌  Listening — speak a question."
        state.started = True

    def apply_output(_event=None):
        idx_str = out_var.get()
        if not idx_str:
            return
        try:
            dev_id = int(idx_str.split("]")[0].lstrip("["))
        except Exception:  # noqa: BLE001
            return
        state.output_device = dev_id

    def apply_speak():
        state.speak_enabled = speak_var.get()

    in_combo.bind("<<ComboboxSelected>>", apply_input)
    out_combo.bind("<<ComboboxSelected>>", apply_output)
    speak_chk.config(command=apply_speak)

    # apply initial selections immediately
    root.after(50, apply_input)
    root.after(50, apply_output)
    root.after(50, apply_speak)

    # ------- transcript -------
    tk.Label(
        root,
        text="LIVE TRANSCRIPT",
        fg=MUTED,
        bg=BG,
        font=label_font,
        anchor="w",
    ).pack(fill="x", padx=14, pady=(6, 4))
    transcript_box = tk.Text(
        root,
        bg=PANEL,
        fg=TEXT,
        font=mono_font,
        relief="flat",
        height=7,
        wrap="word",
        padx=12,
        pady=10,
        highlightthickness=1,
        highlightbackground=BORDER,
        highlightcolor=BORDER,
        insertbackground=ACCENT,
    )
    transcript_box.pack(fill="x", padx=14)
    transcript_box.tag_configure("question", foreground=ACCENT)
    transcript_box.tag_configure("normal", foreground=TEXT)
    transcript_box.config(state="disabled")

    # ------- last question -------
    tk.Label(
        root,
        text="LAST QUESTION",
        fg=MUTED,
        bg=BG,
        font=label_font,
        anchor="w",
    ).pack(fill="x", padx=14, pady=(8, 2))
    last_q_lbl = tk.Label(
        root,
        text="—",
        fg=ACCENT_2,
        bg=BG,
        font=body_font,
        anchor="w",
        wraplength=440,
        justify="left",
    )
    last_q_lbl.pack(fill="x", padx=14, pady=(0, 4))

    # ------- answer -------
    tk.Label(
        root,
        text="SUGGESTED ANSWER",
        fg=ACCENT,
        bg=BG,
        font=label_font,
        anchor="w",
    ).pack(fill="x", padx=14, pady=(8, 4))
    answer_box = tk.Text(
        root,
        bg=PANEL_2,
        fg=TEXT,
        font=big_font,
        relief="flat",
        height=12,
        wrap="word",
        padx=14,
        pady=12,
        highlightthickness=1,
        highlightbackground=ACCENT,
        highlightcolor=ACCENT,
        insertbackground=ACCENT,
    )
    answer_box.pack(fill="both", expand=True, padx=14, pady=(0, 6))
    answer_box.tag_configure("bullet", foreground=ACCENT)
    answer_box.tag_configure("text", foreground=TEXT)
    answer_box.tag_configure("err", foreground=RED)
    answer_box.config(state="disabled")

    # ------- footer -------
    footer = tk.Frame(root, bg=BG)
    footer.pack(fill="x", padx=14, pady=(2, 12))
    tk.Label(
        footer,
        text="SPACE ask · S re-speak · R reset · P pause · ESC quit",
        fg=MUTED,
        bg=BG,
        font=label_font,
    ).pack(side="left")

    # ------- update loop -------
    def render_transcript():
        transcript_box.config(state="normal")
        transcript_box.delete("1.0", "end")
        for line in state.transcript[-TRANSCRIPT_TAIL:]:
            tag = "question" if is_question(line) else "normal"
            transcript_box.insert("end", line + "\n", tag)
        transcript_box.see("end")
        transcript_box.config(state="disabled")

    last_render = {"transcript_len": -1, "answer": "", "last_q": ""}

    def render_answer():
        answer_box.config(state="normal")
        answer_box.delete("1.0", "end")
        text = state.answer or "—"
        for line in text.splitlines():
            stripped = line.lstrip()
            if stripped.startswith(("- ", "• ", "* ")):
                answer_box.insert("end", "  ▸  ", "bullet")
                answer_box.insert("end", stripped[2:].strip() + "\n", "text")
            elif text.startswith("❌"):
                answer_box.insert("end", line + "\n", "err")
            else:
                answer_box.insert("end", line + "\n", "text")
        answer_box.config(state="disabled")

    def update_status():
        if state.error:
            status_lbl.config(text=state.error[:48], fg=RED)
        elif not state.whisper_ready:
            status_lbl.config(text=f"loading {WHISPER_MODEL}…", fg=AMBER)
        elif state.thinking:
            status_lbl.config(text="thinking…", fg=AMBER)
        elif state.paused:
            status_lbl.config(text="paused", fg=MUTED)
        elif state.input_device is None:
            status_lbl.config(text="pick INPUT", fg=AMBER)
        elif state.speaking_now:
            status_lbl.config(text="● capturing", fg=ACCENT)
        else:
            status_lbl.config(text="● ready", fg=GREEN)

    def poll():
        update_status()
        if len(state.transcript) != last_render["transcript_len"]:
            render_transcript()
            last_render["transcript_len"] = len(state.transcript)
        if state.answer != last_render["answer"]:
            render_answer()
            last_render["answer"] = state.answer
        if state.last_question != last_render["last_q"]:
            last_q_lbl.config(text=state.last_question or "—")
            last_render["last_q"] = state.last_question
        root.after(180, poll)

    # ------- hotkeys -------
    def on_space(_event=None):
        if not state.transcript:
            return
        ctx = " ".join(state.transcript[-3:])
        state.last_question = ctx
        threading.Thread(target=ask_llm, args=(ctx,), daemon=True).start()

    def on_reset(_event=None):
        state.transcript = []
        state.answer = "▌  Reset. Awaiting next question."
        state.last_question = ""

    def on_pause(_event=None):
        state.paused = not state.paused

    def on_speak(_event=None):
        if state.answer and not state.answer.startswith("▌"):
            tts_q.put(state.answer)

    def on_quit(_event=None):
        audio_mgr.stop()
        try:
            sd.stop()
        except Exception:  # noqa: BLE001
            pass
        root.destroy()
        os._exit(0)

    for k in ("<space>",):
        root.bind(k, on_space)
    root.bind("<r>", on_reset)
    root.bind("<R>", on_reset)
    root.bind("<p>", on_pause)
    root.bind("<P>", on_pause)
    root.bind("<s>", on_speak)
    root.bind("<S>", on_speak)
    root.bind("<Escape>", on_quit)

    poll()
    return root


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
def main():
    print(f"[helper] starting — Whisper={WHISPER_MODEL} · Groq={GROQ_MODEL}")

    threading.Thread(target=whisper_worker, daemon=True).start()
    threading.Thread(target=tts_worker, daemon=True).start()

    root = build_ui()
    try:
        root.mainloop()
    finally:
        audio_mgr.stop()


if __name__ == "__main__":
    main()
