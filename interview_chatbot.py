"""
Live Interview Assistant — browser tool
=======================================

A browser-based Q&A assistant for live interviews and demos. It captures the
interviewer's question three ways — a Chrome tab / screen's audio (e.g. a video
call), a chosen microphone / loopback device, or plain typing — transcribes it
with Groq Whisper, then streams a suggested answer from Gemini (with Groq as a
fallback) into a clean on-screen panel.

The assistant answers in *your* voice, using the context you put in
`interview_prompt.md` (about you, your role, and the project you're presenting).

Usage
-----
    python interview_chatbot.py
    # then open http://localhost:8888 in Chrome

Environment (.env in the repo root)
-----------------------------------
    GEMINI_API_KEY       — enables Gemini (primary answer model)
    GEMINI_MODEL         — optional, default "gemini-2.0-flash"
    GROQ_API_KEY         — enables Groq (answer fallback + Whisper transcription)
    GROQ_MODEL           — optional, default "llama-3.3-70b-versatile"
    GROQ_WHISPER_MODEL   — optional, default "whisper-large-v3-turbo"

At least one of GEMINI_API_KEY / GROQ_API_KEY is required. Voice capture needs
GROQ_API_KEY (Whisper); manual typing works with either provider.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from google import genai
from google.genai import types

# ── Config ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY and not GROQ_KEY:
    sys.stderr.write("ERROR: set GEMINI_API_KEY or GROQ_API_KEY in .env\n")
    sys.exit(1)

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
PROMPT_PATH = Path(__file__).parent / "interview_prompt.md"

if PROMPT_PATH.exists():
    SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")
else:
    SYSTEM_PROMPT = (
        "You are a live interview assistant. When given an interviewer's "
        "question, draft a clear, confident answer in the first person, as if "
        "the candidate is speaking. Be concise, specific, and never invent facts."
    )
    print(f"WARNING: {PROMPT_PATH} not found — using a generic default prompt")

gemini_client = genai.Client(api_key=API_KEY) if API_KEY else None
groq_client = None
if GROQ_KEY:
    from groq import Groq
    groq_client = Groq(api_key=GROQ_KEY)

# ── State ───────────────────────────────────────────────────────────────
history: list[dict] = []

# ── App ─────────────────────────────────────────────────────────────────
app = FastAPI(title="Interview Assistant")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.post("/ask")
async def ask(request: Request):
    body = await request.json()
    question = body.get("question", "").strip()
    if not question:
        return JSONResponse({"error": "empty question"}, status_code=400)

    history.append({"role": "user", "content": question})

    def _gemini_stream(question: str):
        """Try Gemini streaming. Yields SSE chunks or raises on quota error."""
        contents = []
        for msg in history:
            contents.append(
                types.Content(
                    role="model" if msg["role"] == "model" else "user",
                    parts=[types.Part(text=msg["content"])],
                )
            )
        resp = gemini_client.models.generate_content_stream(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
                max_output_tokens=2048,
            ),
        )
        for chunk in resp:
            text = chunk.text or ""
            if text:
                yield text

    def _groq_generate(question: str) -> str:
        """Groq non-streaming fallback (Groq SDK streams differently)."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for msg in history:
            role = "assistant" if msg["role"] == "model" else "user"
            messages.append({"role": role, "content": msg["content"]})
        resp = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=2048,
            temperature=0.3,
        )
        return resp.choices[0].message.content or ""

    def stream():
        full: list[str] = []
        try:
            if gemini_client:
                yield f"data: {json.dumps({'provider': 'gemini'})}\n\n"
                for text in _gemini_stream(question):
                    full.append(text)
                    yield f"data: {json.dumps({'text': text})}\n\n"
            else:
                raise RuntimeError("Gemini not configured")
        except Exception:
            if groq_client:
                full.clear()
                yield f"data: {json.dumps({'provider': 'groq'})}\n\n"
                try:
                    answer = _groq_generate(question)
                    full.append(answer)
                    yield f"data: {json.dumps({'text': answer})}\n\n"
                except Exception as groq_err:
                    yield f"data: {json.dumps({'error': f'Both providers failed. Groq: {groq_err}'})}\n\n"
            else:
                yield f"data: {json.dumps({'error': 'Gemini quota exhausted and Groq not configured'})}\n\n"

        history.append({"role": "model", "content": "".join(full)})
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/transcribe")
async def transcribe(request: Request):
    """Accept raw audio bytes (webm/opus) in the request body and return the
    Groq Whisper transcription. Used by the in-browser device-selected capture."""
    if not groq_client:
        return JSONResponse(
            {"error": "GROQ_API_KEY not configured — required for transcription"},
            status_code=400,
        )
    audio = await request.body()
    if len(audio) < 1500:  # too short / silence — skip the API call
        return {"text": ""}
    ctype = request.headers.get("content-type", "audio/webm").lower()
    ext = "webm"
    for key, e in (("wav", "wav"), ("ogg", "ogg"), ("mp4", "m4a"), ("m4a", "m4a"), ("mpeg", "mp3"), ("mp3", "mp3")):
        if key in ctype:
            ext = e
            break
    try:
        result = groq_client.audio.transcriptions.create(
            file=(f"audio.{ext}", audio),
            model=GROQ_WHISPER_MODEL,
            response_format="text",
            language="en",
            prompt="A technical interview question about software engineering, systems, and projects.",
        )
        text = result if isinstance(result, str) else getattr(result, "text", "")
        return {"text": (text or "").strip()}
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.post("/clear")
async def clear():
    n = len(history)
    history.clear()
    return {"ok": True, "cleared": n}


@app.get("/health")
def health():
    providers = []
    if gemini_client:
        providers.append(f"gemini:{MODEL}")
    if groq_client:
        providers.append(f"groq:{GROQ_MODEL}")
        providers.append(f"whisper:{GROQ_WHISPER_MODEL}")
    return {"ok": True, "providers": providers, "history": len(history)}


# ── HTML ────────────────────────────────────────────────────────────────
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Live Interview Assistant</title>
<style>
:root {
  --bg: #07070c;
  --panel: #0e0e18;
  --panel-2: #15151f;
  --border: #22222e;
  --text: #f5f5f9;
  --muted: #7a7a86;
  --accent: #fa915a;
  --accent-2: #dc5082;
  --green: #4ade80;
  --red: #ef4444;
  --amber: #facc15;
}
*, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }
body {
  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  background: var(--bg); color: var(--text);
  height: 100vh; display: flex; flex-direction: column; overflow: hidden;
}

/* ── Header ── */
.header {
  background: var(--panel); border-bottom: 1px solid var(--border);
  padding: 10px 20px; display: flex; align-items: center;
  justify-content: space-between; flex-shrink: 0;
}
.header-left { display: flex; align-items: center; gap: 8px; }
.header-left .dot { color: var(--accent); font-size: 14px; }
.header-left h1 {
  font-size: 13px; font-weight: 600; letter-spacing: 1.5px;
  text-transform: uppercase; color: var(--text);
}
.header-right { display: flex; align-items: center; gap: 14px; }
.status-badge {
  display: flex; align-items: center; gap: 6px;
  font-size: 11px; font-family: 'Consolas', monospace;
  text-transform: uppercase; letter-spacing: 1px; color: var(--muted);
}
.status-dot {
  width: 8px; height: 8px; border-radius: 50%; background: var(--muted);
  flex-shrink: 0;
}
.status-dot.listening { background: var(--green); animation: pulse 1.5s infinite; }
.status-dot.processing { background: var(--amber); animation: pulse 0.5s infinite; }
.status-dot.off { background: var(--muted); }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
.clear-btn {
  background: none; border: 1px solid var(--border); border-radius: 6px;
  color: var(--muted); font-size: 11px; padding: 4px 10px; cursor: pointer;
  font-family: 'Consolas', monospace; text-transform: uppercase; letter-spacing: 1px;
  transition: all 0.2s;
}
.clear-btn:hover { border-color: var(--red); color: var(--red); }

/* ── Transcript bar ── */
.transcript-bar {
  background: var(--panel); border-bottom: 1px solid var(--border);
  padding: 6px 20px; display: flex; align-items: center; gap: 10px;
  flex-shrink: 0; min-height: 32px; font-size: 13px;
}
.transcript-bar .mic-icon { font-size: 14px; flex-shrink: 0; }
.transcript-bar .final { color: var(--text); opacity: 0.7; }
.transcript-bar .interim { color: var(--accent); opacity: 0.5; font-style: italic; }
.transcript-bar .placeholder { color: var(--muted); font-style: italic; font-size: 12px; }

/* ── Main area ── */
.main {
  flex: 1; display: flex; flex-direction: column; overflow: hidden; padding: 16px 20px;
  gap: 12px;
}
.section-label {
  font-family: 'Consolas', monospace; font-size: 10px; text-transform: uppercase;
  letter-spacing: 1.5px; margin-bottom: 6px; flex-shrink: 0;
}

/* ── Answer area ── */
.answer-section { flex-shrink: 0; }
.answer-section .section-label { color: var(--accent); }
.answer-box {
  background: var(--panel-2); border: 1px solid var(--accent);
  border-radius: 8px; padding: 18px 22px; font-size: 17px; line-height: 1.65;
  min-height: 100px; max-height: 45vh; overflow-y: auto;
  transition: border-color 0.3s;
}
.answer-box.empty { border-color: var(--border); }
.answer-box .thinking { color: var(--amber); animation: pulse 1s infinite; }
.answer-box .error { color: var(--red); }
.answer-box strong { color: var(--accent); font-weight: 600; }
.answer-box em { color: var(--accent-2); }
.answer-box code {
  background: var(--panel); padding: 1px 5px; border-radius: 3px;
  font-family: 'Consolas', monospace; font-size: 0.9em;
}
.answer-box .md-bullet { color: var(--accent); margin-right: 4px; }

/* ── History ── */
.history-section { flex: 1; overflow-y: auto; min-height: 0; }
.history-section .section-label { color: var(--muted); }
.history-list { display: flex; flex-direction: column; gap: 8px; }
.history-item {
  background: var(--panel); border: 1px solid var(--border); border-radius: 6px;
  padding: 10px 14px; cursor: pointer; transition: border-color 0.2s;
}
.history-item:hover { border-color: var(--accent); }
.history-item .q {
  color: var(--accent-2); font-weight: 600; font-size: 13px; margin-bottom: 4px;
}
.history-item .a {
  color: var(--text); opacity: 0.75; font-size: 13px; line-height: 1.45;
  max-height: 60px; overflow: hidden; position: relative;
}
.history-item.expanded .a { max-height: none; }
.history-empty {
  color: var(--muted); font-style: italic; font-size: 13px; text-align: center;
  padding: 20px;
}

/* ── Input bar ── */
.input-bar {
  background: var(--panel); border-top: 1px solid var(--border);
  padding: 10px 20px; display: flex; align-items: center; gap: 10px;
  flex-shrink: 0;
}
.mic-btn {
  width: 42px; height: 42px; border-radius: 50%;
  border: 2px solid var(--border); background: var(--panel-2);
  color: var(--text); font-size: 20px; cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  transition: all 0.2s; flex-shrink: 0;
}
.mic-btn.active { border-color: var(--green); background: rgba(74,222,128,0.08); }
.mic-btn.unavailable { border-color: var(--red); opacity: 0.5; cursor: not-allowed; }
.text-input {
  flex: 1; background: var(--panel-2); border: 1px solid var(--border);
  border-radius: 8px; padding: 10px 16px; color: var(--text);
  font-size: 15px; font-family: inherit; outline: none;
  transition: border-color 0.2s;
}
.text-input:focus { border-color: var(--accent); }
.text-input::placeholder { color: var(--muted); }
.send-btn {
  background: var(--accent); color: #000; border: none; border-radius: 8px;
  padding: 10px 22px; font-size: 15px; font-weight: 600; cursor: pointer;
  transition: opacity 0.2s; flex-shrink: 0;
}
.send-btn:hover { opacity: 0.85; }
.send-btn:disabled { opacity: 0.3; cursor: not-allowed; }

.shortcuts {
  text-align: center; font-size: 10px; color: var(--muted);
  font-family: 'Consolas', monospace; padding: 3px 20px 7px;
  background: var(--panel); flex-shrink: 0; letter-spacing: 0.5px;
}

/* ── Source / capture bar ── */
.source-bar {
  background: var(--panel); border-bottom: 1px solid var(--border);
  padding: 8px 20px; display: flex; align-items: center; gap: 10px;
  flex-shrink: 0; flex-wrap: wrap;
}
.listen-btn {
  background: var(--panel-2); border: 2px solid var(--border); border-radius: 8px;
  color: var(--text); font-size: 13px; font-weight: 600; padding: 7px 16px;
  cursor: pointer; transition: all 0.2s; white-space: nowrap;
}
.listen-btn.primary { border-color: var(--accent); color: var(--accent); }
.listen-btn.active { border-color: var(--green) !important; background: rgba(74,222,128,0.1); color: var(--green) !important; }
.listen-btn.unavailable { border-color: var(--red); opacity: 0.5; cursor: not-allowed; }
.device-select {
  flex: 1; min-width: 180px; background: var(--panel-2); border: 1px solid var(--border);
  border-radius: 8px; color: var(--text); font-size: 13px; padding: 7px 10px;
  font-family: inherit; outline: none; cursor: pointer;
}
.device-select:focus { border-color: var(--accent); }
.icon-btn {
  background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
  color: var(--muted); font-size: 14px; padding: 7px 11px; cursor: pointer;
  transition: all 0.2s;
}
.icon-btn:hover { border-color: var(--accent); color: var(--accent); }
.level-wrap {
  width: 90px; height: 8px; background: var(--panel-2); border: 1px solid var(--border);
  border-radius: 4px; overflow: hidden; flex-shrink: 0;
}
.level-fill {
  height: 100%; width: 0%; background: var(--green); transition: width 0.05s linear;
}
.sens {
  display: flex; align-items: center; gap: 6px; font-size: 10px; color: var(--muted);
  font-family: 'Consolas', monospace; text-transform: uppercase; letter-spacing: 1px;
}
.sens input[type=range] { width: 80px; accent-color: var(--accent); cursor: pointer; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--muted); }
</style>
</head>
<body>

<!-- Header -->
<div class="header">
  <div class="header-left">
    <span class="dot">&#9679;</span>
    <h1>Live Interview Assistant</h1>
  </div>
  <div class="header-right">
    <div class="status-badge">
      <span class="status-dot off" id="statusDot"></span>
      <span id="statusText">ready</span>
    </div>
    <button class="clear-btn" onclick="clearHistory()">Clear</button>
  </div>
</div>

<!-- Source / capture bar -->
<div class="source-bar">
  <button class="listen-btn primary" id="displayBtn" onclick="toggleDisplay()" title="Capture a Chrome tab or screen's audio — e.g. the Google Meet tab (Ctrl+D)">&#9654; PC / Tab Audio</button>
  <button class="listen-btn" id="listenBtn" onclick="toggleListen()" title="Listen to the selected mic / Stereo-Mix device (Ctrl+M)">&#9654; Mic</button>
  <select class="device-select" id="deviceSelect" title="Microphone device (for Mic mode)"></select>
  <button class="icon-btn" id="refreshBtn" onclick="loadDevices(true)" title="Refresh device list">&#8635;</button>
  <div class="level-wrap" title="Input level"><div class="level-fill" id="levelFill"></div></div>
  <label class="sens">sens<input type="range" id="sensRange" min="1" max="60" value="12"></label>
</div>

<!-- Transcript bar -->
<div class="transcript-bar">
  <span class="mic-icon" id="transcriptIcon">&#127908;</span>
  <span id="transcriptText"><span class="placeholder">Pick a source and click Listen &mdash; or just type below.</span></span>
</div>

<!-- Main content -->
<div class="main">
  <!-- Current answer -->
  <div class="answer-section">
    <div class="section-label">Suggested Answer</div>
    <div class="answer-box empty" id="answerBox">
      <span style="color:var(--muted); font-style:italic;">Waiting for a question...</span>
    </div>
  </div>

  <!-- History -->
  <div class="history-section">
    <div class="section-label">Conversation History</div>
    <div class="history-list" id="historyList">
      <div class="history-empty" id="historyEmpty">No questions yet</div>
    </div>
  </div>
</div>

<!-- Input bar -->
<div class="input-bar">
  <input class="text-input" id="textInput" placeholder="Type a question..." autocomplete="off">
  <button class="send-btn" id="sendBtn" onclick="sendFromInput()">Send</button>
</div>
<div class="shortcuts">Ctrl+D PC/tab audio &middot; Ctrl+M mic &middot; Enter send &middot; Ctrl+L clear</div>

<script>
// ── State ──
let isListening = false;     // capture loop active
let isProcessing = false;    // an answer is being generated
let finalTranscript = '';    // (kept for compatibility with input/clear helpers)
let silenceTimer = null;     // (unused; kept so existing clearTimeout calls are harmless)

// audio capture
let mediaStream = null, audioCtx = null, analyser = null, vadBuf = null, vadTimer = null;
let recorder = null, recChunks = [], speaking = false, lastLoud = 0, speechStart = 0;
const supportsCapture = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);

const SILENCE_MS = 900;      // end-of-utterance silence gap
const MIN_UTTER_MS = 400;    // ignore blips shorter than this
const MAX_UTTER_MS = 15000;  // force-flush very long utterances

// ── DOM ──
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const transcriptText = document.getElementById('transcriptText');
const transcriptIcon = document.getElementById('transcriptIcon');
const answerBox = document.getElementById('answerBox');
const historyList = document.getElementById('historyList');
const historyEmpty = document.getElementById('historyEmpty');
const listenBtn = document.getElementById('listenBtn');
const displayBtn = document.getElementById('displayBtn');
const deviceSelect = document.getElementById('deviceSelect');
const sensRange = document.getElementById('sensRange');
const levelFill = document.getElementById('levelFill');
const textInput = document.getElementById('textInput');
const sendBtn = document.getElementById('sendBtn');

// ── Device enumeration ──
async function loadDevices(forcePermission) {
  if (!supportsCapture) {
    setStatus('Capture not supported — use text input', 'off');
    listenBtn.classList.add('unavailable');
    listenBtn.disabled = true;
    return;
  }
  try {
    if (forcePermission) {
      // briefly open the default mic to unlock device labels
      const tmp = await navigator.mediaDevices.getUserMedia({audio: true});
      tmp.getTracks().forEach(t => t.stop());
    }
    const devices = await navigator.mediaDevices.enumerateDevices();
    const inputs = devices.filter(d => d.kind === 'audioinput');
    const prev = deviceSelect.value;
    deviceSelect.innerHTML = '';
    inputs.forEach((d, i) => {
      const opt = document.createElement('option');
      opt.value = d.deviceId;
      opt.textContent = d.label || ('Input ' + (i + 1));
      deviceSelect.appendChild(opt);
    });
    // prefer Stereo Mix / loopback — captures everything playing on the PC (incl. Meet)
    const loop = inputs.find(d => /stereo mix|loopback|what u hear|cable output/i.test(d.label));
    if (prev && inputs.some(d => d.deviceId === prev)) deviceSelect.value = prev;
    else if (loop) deviceSelect.value = loop.deviceId;
    if (!inputs.length) setStatus('No input devices found', 'off');
    else if (!isListening) setStatus('Ready — pick source & Listen', 'off');
  } catch (e) {
    setStatus('Mic permission needed — click ↻', 'off');
  }
}

// ── Capture control ──
let captureMode = null;  // 'mic' | 'pc'

// Mic mode: listen to the selected input device (mic or Stereo Mix)
async function toggleListen() {
  if (!supportsCapture) return;
  if (isListening) { stopListen(); return; }
  const deviceId = deviceSelect.value;
  const constraints = {echoCancellation: false, noiseSuppression: false, autoGainControl: false};
  if (deviceId) constraints.deviceId = {exact: deviceId};
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: constraints});
  } catch (e) {
    setStatus('Could not open that device', 'off');
    return;
  }
  beginCapture(stream, 'mic');
}

// PC/Tab mode: capture a Chrome tab's or the screen's audio (e.g. Google Meet)
async function toggleDisplay() {
  if (isListening) { stopListen(); return; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
    setStatus('Tab capture not supported here', 'off');
    return;
  }
  let stream;
  try {
    // video must be requested to be allowed audio; we discard the video track
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false},
    });
  } catch (e) {
    setStatus('Capture cancelled', 'off');
    return;
  }
  stream.getVideoTracks().forEach(t => t.stop());  // audio only
  if (!stream.getAudioTracks().length) {
    stream.getTracks().forEach(t => t.stop());
    setStatus('No audio shared', 'off');
    showTranscript('', 'Re-open and tick "Also share tab audio" (pick the Meet tab).');
    return;
  }
  // reset if the user stops sharing from Chrome's banner
  stream.getAudioTracks()[0].addEventListener('ended', () => { if (isListening) stopListen(); });
  beginCapture(stream, 'pc');
}

function beginCapture(stream, mode) {
  mediaStream = stream;
  captureMode = mode;
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const src = audioCtx.createMediaStreamSource(mediaStream);
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024;
  vadBuf = new Uint8Array(analyser.fftSize);
  src.connect(analyser);

  isListening = true;
  speaking = false;
  const btn = mode === 'pc' ? displayBtn : listenBtn;
  btn.classList.add('active');
  btn.innerHTML = '&#9632; Stop';
  setStatus(mode === 'pc' ? 'Capturing PC/tab audio...' : 'Listening...', 'listening');
  vadTimer = setInterval(vadTick, 40);
}

function stopListen() {
  isListening = false;
  speaking = false;
  clearInterval(vadTimer); vadTimer = null;
  if (recorder && recorder.state !== 'inactive') { recorder.onstop = null; try { recorder.stop(); } catch(e){} }
  recorder = null; recChunks = [];
  if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }
  if (audioCtx) { try { audioCtx.close(); } catch(e){} audioCtx = null; }
  analyser = null;
  levelFill.style.width = '0%';
  listenBtn.classList.remove('active'); listenBtn.innerHTML = '&#9654; Mic';
  displayBtn.classList.remove('active'); displayBtn.innerHTML = '&#9654; PC / Tab Audio';
  captureMode = null;
  setStatus('Stopped', 'off');
  showTranscript('', '');
}

// ── Voice-activity detection ──
function rmsNow() {
  analyser.getByteTimeDomainData(vadBuf);
  let sum = 0;
  for (let i = 0; i < vadBuf.length; i++) { const v = (vadBuf[i] - 128) / 128; sum += v * v; }
  return Math.sqrt(sum / vadBuf.length);
}

function vadTick() {
  if (!analyser) return;
  const rms = rmsNow();
  const threshold = (parseInt(sensRange.value, 10) || 12) / 2000;  // 0.0005 .. 0.03
  levelFill.style.width = Math.min(100, (rms / threshold) * 40) + '%';
  levelFill.style.background = rms > threshold ? 'var(--accent)' : 'var(--green)';

  const now = performance.now();
  if (rms > threshold) {
    lastLoud = now;
    if (!speaking && !isProcessing) {  // don't capture while an answer is streaming
      speaking = true;
      startRecorder();
    }
  }
  if (speaking && (now - lastLoud > SILENCE_MS || now - speechStart > MAX_UTTER_MS)) {
    speaking = false;
    stopRecorder();
  }
}

function pickMime() {
  const cands = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus'];
  for (const m of cands) { if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) return m; }
  return '';
}

function startRecorder() {
  recChunks = [];
  speechStart = performance.now();
  const mime = pickMime();
  try {
    recorder = mime ? new MediaRecorder(mediaStream, {mimeType: mime}) : new MediaRecorder(mediaStream);
  } catch (e) { recorder = new MediaRecorder(mediaStream); }
  recorder.ondataavailable = (e) => { if (e.data && e.data.size) recChunks.push(e.data); };
  recorder.onstop = () => {
    const dur = performance.now() - speechStart;
    const blob = new Blob(recChunks, {type: recorder ? recorder.mimeType : 'audio/webm'});
    recChunks = [];
    if (dur >= MIN_UTTER_MS && blob.size >= 1500) sendForTranscription(blob);
    else if (isListening && !isProcessing) setStatus('Listening...', 'listening');
  };
  showTranscript('', 'hearing audio…');
  recorder.start();
}

function stopRecorder() {
  if (recorder && recorder.state !== 'inactive') { try { recorder.stop(); } catch(e){} }
}

async function sendForTranscription(blob) {
  setStatus('Transcribing...', 'processing');
  try {
    const resp = await fetch('/transcribe', {method: 'POST', headers: {'Content-Type': 'audio/webm'}, body: blob});
    const data = await resp.json();
    if (data.error) { console.error('transcribe:', data.error); setStatus('STT error', 'off'); }
    const text = (data.text || '').trim();
    if (text && text.length > 2) {
      showTranscript(text, '');
      submitQuestion(text);
    } else if (isListening && !isProcessing) {
      setStatus('Listening...', 'listening');
    }
  } catch (e) {
    if (isListening) setStatus('Listening...', 'listening');
  }
}

function setStatus(text, mode) {
  statusText.textContent = text;
  statusDot.className = 'status-dot ' + (mode || 'off');
}

function showTranscript(final, interim) {
  if (!final && !interim) {
    transcriptText.innerHTML = '<span class="placeholder">Pick a source and click Listen &mdash; or just type below.</span>';
    return;
  }
  let html = '';
  if (final) html += '<span class="final">' + escapeHtml(final) + '</span>';
  if (interim) html += ' <span class="interim">' + escapeHtml(interim) + '</span>';
  transcriptText.innerHTML = html;
}

// ── Submit question ──
async function submitQuestion(text) {
  if (isProcessing || !text.trim()) return;
  isProcessing = true;
  sendBtn.disabled = true;
  setStatus('Thinking...', 'processing');
  clearTimeout(silenceTimer);

  answerBox.classList.remove('empty');
  answerBox.innerHTML = '<span class="thinking">Thinking...</span>';

  let fullAnswer = '';
  try {
    const resp = await fetch('/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: text}),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});

      const parts = buffer.split('\n\n');
      buffer = parts.pop();

      for (const block of parts) {
        for (const line of block.split('\n')) {
          if (!line.startsWith('data: ')) continue;
          const data = line.slice(6);
          if (data === '[DONE]') {
            addToHistory(text, fullAnswer);
            isProcessing = false;
            sendBtn.disabled = false;
            setStatus(isListening ? 'Listening...' : 'Ready', isListening ? 'listening' : 'off');
            return;
          }
          try {
            const parsed = JSON.parse(data);
            if (parsed.provider) {
              setStatus('via ' + parsed.provider, 'processing');
            }
            if (parsed.text) {
              fullAnswer += parsed.text;
              answerBox.innerHTML = renderMarkdown(fullAnswer);
              answerBox.scrollTop = answerBox.scrollHeight;
            }
            if (parsed.error) {
              answerBox.innerHTML = '<span class="error">Error: ' + escapeHtml(parsed.error) + '</span>';
            }
          } catch(e) { /* ignore parse errors */ }
        }
      }
    }
  } catch(err) {
    answerBox.innerHTML = '<span class="error">Network error: ' + escapeHtml(err.message) + '</span>';
  }
  isProcessing = false;
  sendBtn.disabled = false;
  setStatus(isListening ? 'Listening...' : 'Ready', isListening ? 'listening' : 'off');
  if (fullAnswer) addToHistory(text, fullAnswer);
}

function sendFromInput() {
  const text = textInput.value.trim();
  if (!text) return;
  textInput.value = '';
  clearTimeout(silenceTimer);
  finalTranscript = '';
  showTranscript('', '');
  submitQuestion(text);
}

// ── History ──
function addToHistory(question, answer) {
  historyEmpty.style.display = 'none';
  const item = document.createElement('div');
  item.className = 'history-item';
  item.innerHTML =
    '<div class="q">Q: ' + escapeHtml(question) + '</div>' +
    '<div class="a">' + renderMarkdown(answer) + '</div>';
  item.onclick = () => item.classList.toggle('expanded');
  historyList.prepend(item);
}

async function clearHistory() {
  try { await fetch('/clear', {method: 'POST'}); } catch(e) { /* ok */ }
  historyList.innerHTML = '<div class="history-empty" id="historyEmpty">No questions yet</div>';
  answerBox.innerHTML = '<span style="color:var(--muted);font-style:italic;">Waiting for a question...</span>';
  answerBox.classList.add('empty');
  finalTranscript = '';
  showTranscript('', '');
}

// ── Markdown rendering ──
function renderMarkdown(text) {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(?<!\*)\*([^*]+?)\*(?!\*)/g, '<em>$1</em>')
    .replace(/`(.+?)`/g, '<code>$1</code>')
    .replace(/^[-*] (.+)$/gm, '<span class="md-bullet">&#9656;</span> $1')
    .replace(/\n/g, '<br>');
}

function escapeHtml(text) {
  const d = document.createElement('div');
  d.textContent = text;
  return d.innerHTML;
}

// ── Keyboard shortcuts ──
textInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendFromInput(); }
});
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey && (e.key === 'd' || e.key === 'D')) { e.preventDefault(); toggleDisplay(); }
  if (e.ctrlKey && (e.key === 'm' || e.key === 'M')) { e.preventDefault(); toggleListen(); }
  if (e.ctrlKey && (e.key === 'l' || e.key === 'L')) { e.preventDefault(); clearHistory(); }
});

// restart capture when the source device is changed mid-session
deviceSelect.addEventListener('change', () => {
  if (isListening) { stopListen(); toggleListen(); }
});

// ── Init ──
loadDevices(true);
</script>
</body>
</html>
"""

# ── Entry point ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    providers = []
    if gemini_client:
        providers.append(f"Gemini ({MODEL})")
    if groq_client:
        providers.append(f"Groq ({GROQ_MODEL})")
    print(f"[interview] Providers: {' -> '.join(providers) or 'NONE'}")
    print(f"[interview] Prompt: {len(SYSTEM_PROMPT):,} chars from {PROMPT_PATH}")
    print(f"[interview] Open http://localhost:8888 in Chrome")
    uvicorn.run(app, host="127.0.0.1", port=8888)
