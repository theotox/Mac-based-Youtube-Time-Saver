"""
app.py
======
YouTube Evaluator & Summarizer — Flask app, ported for macOS / 16 GB Apple Silicon.

Key design for the 16 GB memory budget:
    * Only one video pipeline runs at a time (MAX_CONCURRENT_JOBS=1).
    * Whisper and the Gemma 4 E4B LLM are loaded and unloaded *sequentially*
      via model_manager.MANAGER, so they never share RAM.
    * Models are auto-downloaded (safely, via .part temp files) when missing.
    * Startup verification checks binaries/models on disk (and triggers
      auto-download) instead of requiring both HTTP servers to be pre-running.

All runtime configuration lives in `.env` (see .env.example); `config.json`
supplies prompts and the supported language list.
"""

import os
import re
import sys
import time
import glob
import uuid
import json
import socket
import signal
import ipaddress
import threading
from collections import OrderedDict
from urllib.parse import urlparse, parse_qs, quote, urljoin

import requests
import yt_dlp
from ddgs import DDGS
from flask import Flask, render_template, request, jsonify, Response, make_response

# Loading model_manager also loads .env into os.environ (dotenv or fallback).
import model_manager
from model_manager import MANAGER, ModelConfig, ModelMissingError, required_binaries, _binary_available

from pdf_report import build_report_pdf, FONT as PDF_REPORT_FONT

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Resource vs. data directories.
#  • When frozen (PyInstaller bundle) the app lives in a READ-ONLY bundle, so
#    shipped resources (config.json, templates, fonts, bundled binaries) are
#    read from sys._MEIPASS, while every WRITE (models, uploads, logs, .pids)
#    goes to a writable per-user data dir.
#  • In normal (dev) mode both resolve to the app folder, so existing behaviour
#    is byte-for-byte unchanged.
# ---------------------------------------------------------------------------
if getattr(sys, "frozen", False):
    RESOURCE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.environ.get("YTS_DATA_DIR") or os.path.expanduser(
        os.path.join("~", "Library", "Application Support", "Yts")
    )
else:
    RESOURCE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = RESOURCE_DIR
BASE_DIR = DATA_DIR
os.makedirs(DATA_DIR, exist_ok=True)

CONFIG_PATH = os.environ.get("CONFIG_PATH", os.path.join(RESOURCE_DIR, "config.json"))

app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024


# ---------------------------------------------------------------------------
# Configuration: env-first, merged with config.json prompts/languages.
# ---------------------------------------------------------------------------
def _env(key, default=""):
    return os.environ.get(key, default)


def _env_int(key, default):
    raw = _env(key, "")
    if raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(key, default):
    raw = _env(key, "")
    if raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(key, default):
    raw = _env(key, "").strip().lower()
    if raw == "":
        return default
    return raw in ("1", "true", "yes", "on")


def load_config():
    """Build the runtime CONFIG from config.json + .env overrides."""
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)

    llm_backend = _env("LLM_BACKEND", "llama.cpp").strip().lower()
    # Remote service routing. When LOCAL_* is false, the app talks to an
    # already-running server on REMOTE_*_IP:PORT and skips local process
    # management (no download, no spawn). This lets the heavy models run on a
    # stronger machine while the UI runs on a laptop.
    local_whisper = _env_bool("LOCAL_WHISPER", True)
    local_llm = _env_bool("LOCAL_LLM", True)
    cfg["services"] = {
        "local_whisper": local_whisper,
        "local_llm": local_llm,
        "remote_whisper_ip": _env("REMOTE_WHISPER_IP", "127.0.0.1"),
        "remote_whisper_port": _env_int("REMOTE_WHISPER_PORT", 8090),
        "remote_llm_ip": _env("REMOTE_LLM_IP", "127.0.0.1"),
        "remote_llm_port": _env_int("REMOTE_LLM_PORT", 8080),
    }
    # Effective host/port: remote when the corresponding local flag is off.
    if local_llm:
        llm_host = _env("LLM_HOST", cfg.get("llm", {}).get("host", "127.0.0.1"))
        llm_port = _env_int("LLM_PORT", cfg.get("llm", {}).get("port", 8080))
    else:
        llm_host = cfg["services"]["remote_llm_ip"]
        llm_port = cfg["services"]["remote_llm_port"]
    llm_model = _env("LLM_MODEL", cfg.get("llm", {}).get("model", "gemma-4-E4B"))

    if local_whisper:
        whisper_host = _env("WHISPER_HOST", cfg.get("whisper", {}).get("host", "127.0.0.1"))
        whisper_port = _env_int("WHISPER_PORT", cfg.get("whisper", {}).get("port", 8090))
    else:
        whisper_host = cfg["services"]["remote_whisper_ip"]
        whisper_port = cfg["services"]["remote_whisper_port"]

    cfg["llm"] = {
        "host": llm_host,
        "port": llm_port,
        "model": llm_model,
        "backend": llm_backend,
        "endpoint": "/v1/chat/completions",
        "timeout": _env_int("LLM_TIMEOUT", 300),
        "temperature": _env_float("LLM_TEMPERATURE", 0.2),
        "chat_template_kwargs": cfg.get("llm", {}).get("chat_template_kwargs"),
        "remote": not local_llm,
        "max_tokens": _env_int("LLM_MAX_OUTPUT_TOKENS", 1024),
        # Larger output budget for the on-demand "detailed summary" (long-form),
        # which is deliberately longer than the compact report. Must still fit
        # within LLM_CTX_SIZE minus the prompt.
        "deep_max_tokens": _env_int("LLM_DEEP_MAX_TOKENS", 3072),
        # Anti-repetition sampling. Long-form generation on small GGUF models
        # (Gemma 4 E4B) degenerates into a repetition loop — the same sentence
        # emitted dozens of times — especially at low temperature. These penalties
        # push the sampler away from tokens it has already produced. Values are
        # OpenAI-compatible and honoured by llama-server /v1/chat/completions;
        # llama.cpp's own build ignores unknown fields, so this is harmless.
        # repetition_penalty: 1.0 = off; ~1.05-1.2 is a gentle, safe range.
        "repetition_penalty": _env_float("LLM_REPETITION_PENALTY", 1.1),
        # frequency_penalty adds a penalty proportional to how often a token has
        # appeared (OpenAI range -2.0..2.0). A small positive value breaks loops
        # without making the model avoid naming real entities (which presence_penalty
        # can over-do). Keep this low.
        "frequency_penalty": _env_float("LLM_FREQUENCY_PENALTY", 0.2),
        # presence_penalty is a flat penalty on any token that has appeared at
        # all; default 0.0 so it doesn't suppress repeated proper nouns.
        "presence_penalty": _env_float("LLM_PRESENCE_PENALTY", 0.0),
    }
    # A remote Whisper cannot be invoked as a local CLI subprocess, so force
    # the HTTP server path whenever LOCAL_WHISPER is false.
    whisper_mode = _env("WHISPER_MODE", "cli").lower()
    if not local_whisper:
        whisper_mode = "server"
    cfg["whisper"] = {
        "host": whisper_host,
        "port": whisper_port,
        "mode": whisper_mode,
        "endpoint": "/inference",
        "timeout": _env_int("WHISPER_TIMEOUT", 600),
        "audio_format": _env("WHISPER_AUDIO_FORMAT", "wav"),
        "audio_bitrate": _env("WHISPER_AUDIO_BITRATE", "64k"),
        "remote": not local_whisper,
    }
    cfg["server"] = {
        # Default port 8444: macOS Control Center / AirPlay Receiver binds 5000
        # (and 7000) and returns HTTP 403, which otherwise masks a dead app.
        "host": _env("FLASK_HOST", "127.0.0.1"),
        "port": _env_int("FLASK_PORT", 8444),
        "debug": _env_bool("FLASK_DEBUG", False),
        "trust_proxy": _env_bool("TRUST_PROXY", False),
    }
    cfg["pipeline"] = {
        "max_concurrent": _env_int("MAX_CONCURRENT_JOBS", 1),
        "max_jobs_per_client": _env_int("MAX_JOBS_PER_CLIENT", 1),
        "max_video_minutes": _env_int("MAX_VIDEO_MINUTES", 90),
        "wait_timeout": _env_int("JOB_WAIT_TIMEOUT", 1800),
        "retain_finished_seconds": _env_int("JOB_RETAIN_SECONDS", 600),
        "part_cleanup_hours": _env_float("PART_CLEANUP_HOURS", 1),
        "sweep_interval_minutes": _env_int("SWEEP_INTERVAL_MINUTES", 30),
    }
    cfg["chat"] = {
        "system_prompt": cfg.get("chat", {}).get(
            "system_prompt", "You answer questions about a video."
        ),
        "max_sessions": _env_int("MAX_SESSIONS", 25),
        "include_transcript": _env_bool("CHAT_INCLUDE_TRANSCRIPT", True),
        "max_transcript_chars": _env_int("CHAT_MAX_TRANSCRIPT_CHARS", 24000),
        "max_history": _env_int("CHAT_MAX_HISTORY", 20),
        "max_message_chars": _env_int("CHAT_MAX_MESSAGE_CHARS", 4000),
        # For long videos the raw transcript can't fit the chat context. When a
        # full-coverage digest exists (produced by map-reduce summarization) and
        # the transcript exceeds the budget, chat uses the digest instead of the
        # truncated first slice so it can answer about the whole video.
        "prefer_digest_for_long": _env_bool("CHAT_PREFER_DIGEST", True),
        "temperature": _env_float("LLM_CHAT_TEMPERATURE", 0.4),
    }
    # Long-video summarization (map-reduce). Short transcripts (<= max_input_chars)
    # stay on the single-pass path. Longer ones are split into chunks, each
    # condensed, then the condensed parts are rolled up until the whole video fits
    # the single-pass budget — so the *middle* of a 1h+ video is never dropped.
    cfg["summarize"] = {
        "max_input_chars": _env_int("SUMMARIZE_MAX_TRANSCRIPT_CHARS", 12000),
        "chunk_chars": _env_int("SUMMARIZE_CHUNK_CHARS", 8000),
        "chunk_overlap_chars": _env_int("SUMMARIZE_CHUNK_OVERLAP", 600),
        "chunk_max_tokens": _env_int("SUMMARIZE_CHUNK_MAX_TOKENS", 512),
        "max_reduce_rounds": _env_int("SUMMARIZE_MAX_REDUCE_ROUNDS", 6),
        # On-demand "detailed summary" (long-form): richer per-chunk condensation
        # and a larger roll-up budget, built from the FULL transcript so it is
        # more inclusive than the compact report.
        "deep_chunk_max_tokens": _env_int("SUMMARIZE_DEEP_CHUNK_MAX_TOKENS", 640),
    }
    cfg["search"] = {
        "enabled": _env_bool("SEARCH_ENABLED", True),
        "refine_query": _env_bool("SEARCH_REFINE_QUERY", True),
        "ddg_max_results": _env_int("SEARCH_DDG_MAX_RESULTS", 5),
        "wiki_max_results": _env_int("SEARCH_WIKI_MAX_RESULTS", 3),
        "fetch_pages": _env_int("SEARCH_FETCH_PAGES", 2),
        "max_page_chars": _env_int("SEARCH_MAX_PAGE_CHARS", 2000),
        "timeout": _env_int("SEARCH_TIMEOUT", 15),
    }
    cfg["model_preset"] = {
        "mode": os.environ.get("YTS_MODEL_PRESET", "auto"),
        "tier": os.environ.get("YTS_MODEL_TIER", "unknown"),
        "llm_model": cfg["llm"]["model"],
        "llm_ctx": _env_int("LLM_CTX_SIZE", 8192),
        "llm_threads": _env_int("LLM_THREADS", 4),
    }
    cfg.setdefault("languages", ["English"])
    cfg.setdefault("system_prompt", "")
    cfg.setdefault(
        "startup_checks",
        {"enabled": True, "timeout": 5, "llm_models_endpoint": "/v1/models"},
    )
    return cfg


CONFIG = load_config()
TRUST_PROXY = bool(CONFIG.get("server", {}).get("trust_proxy", False))

# Surface the hardware-aware model selection at startup ("seeing" the app pick a
# tier). Set MODEL_PRESET=manual in .env to pin your own models instead.
_mp = CONFIG["model_preset"]
print(
    f"[models] preset={_mp['mode']} tier={_mp['tier']} "
    f"llm={_mp['llm_model']} ctx={_mp['llm_ctx']} threads={_mp['llm_threads']}"
)


@app.errorhandler(413)
def request_too_large(e):
    return jsonify({"error": "Request body too large"}), 413


def client_ip():
    if TRUST_PROXY:
        forwarded = request.headers.get("X-Forwarded-For", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"


def valid_language(language):
    allowed = CONFIG.get("languages", ["English"])
    return language if language in allowed else "English"


# ---------------------------------------------------------------------------
# Jobs: per-request pipeline status + FIFO queue with a concurrency cap.
# ---------------------------------------------------------------------------
PIPELINE_CFG = CONFIG.get("pipeline", {})
MAX_CONCURRENT_JOBS = int(PIPELINE_CFG.get("max_concurrent", 1))
MAX_JOBS_PER_CLIENT = int(PIPELINE_CFG.get("max_jobs_per_client", 1))
MAX_VIDEO_MINUTES = int(PIPELINE_CFG.get("max_video_minutes", 90))
PART_MAX_AGE_HOURS = float(PIPELINE_CFG.get("part_cleanup_hours", 1))
SWEEP_INTERVAL_SECONDS = int(PIPELINE_CFG.get("sweep_interval_minutes", 30)) * 60
JOB_WAIT_TIMEOUT = int(PIPELINE_CFG.get("wait_timeout", 1800))
JOB_RETAIN_SECONDS = int(PIPELINE_CFG.get("retain_finished_seconds", 600))

JOBS = OrderedDict()
JOB_QUEUE = []
_running_jobs = 0
_jobs_lock = threading.Lock()


def new_job(job_id, client_ip=None):
    """Create a job. Returns (job, error) where error is 'duplicate' or 'limit'."""
    prune_jobs()
    with _jobs_lock:
        existing = JOBS.get(job_id)
        if existing is not None and not existing["finished_at"]:
            return None, "duplicate"
        if client_ip and MAX_JOBS_PER_CLIENT > 0:
            active = sum(
                1
                for job in JOBS.values()
                if job.get("client_ip") == client_ip and not job.get("finished_at")
            )
            if active >= MAX_JOBS_PER_CLIENT:
                return None, "limit"
        job = {
            "phase": "queued",
            "start_time": time.time(),
            "step_times": [],
            "current_step_start": time.time(),
            "queue_position": None,
            "finished_at": None,
            "client_ip": client_ip,
            "detail": "",
            "result": None,
            "error": None,
        }
        JOBS[job_id] = job
    return job, None


def set_job_detail(job_id, detail):
    with _jobs_lock:
        job = JOBS.get(job_id)
        if job is not None:
            job["detail"] = detail


def prune_jobs():
    now = time.time()
    with _jobs_lock:
        expired = [
            jid
            for jid, job in JOBS.items()
            if job["finished_at"] and now - job["finished_at"] > JOB_RETAIN_SECONDS
        ]
        for jid in expired:
            JOBS.pop(jid, None)


def wait_for_slot(job_id):
    """Blocks until this job holds a pipeline slot, FIFO by arrival order."""
    global _running_jobs
    deadline = time.time() + JOB_WAIT_TIMEOUT
    with _jobs_lock:
        JOB_QUEUE.append(job_id)
    while True:
        with _jobs_lock:
            position = JOB_QUEUE.index(job_id)
            if JOBS.get(job_id) is not None:
                JOBS[job_id]["queue_position"] = position
            if position == 0 and _running_jobs < MAX_CONCURRENT_JOBS:
                JOB_QUEUE.pop(0)
                _running_jobs += 1
                return
        if time.time() > deadline:
            with _jobs_lock:
                if job_id in JOB_QUEUE:
                    JOB_QUEUE.remove(job_id)
            raise TimeoutError(
                f"The queue is too busy: no free slot within {JOB_WAIT_TIMEOUT}s. "
                f"Please try again later."
            )
        time.sleep(0.5)


def release_slot():
    global _running_jobs
    with _jobs_lock:
        _running_jobs -= 1


def job_snapshot(job):
    snap = {
        "phase": job["phase"],
        "elapsed": 0,
        "step_times": list(job["step_times"]),
        "queue_position": job["queue_position"],
        "detail": job.get("detail", ""),
    }
    if job["start_time"] and job["phase"] not in ("done", "error"):
        snap["elapsed"] = round(time.time() - job["start_time"])
        if job["current_step_start"]:
            snap["current_step_elapsed"] = round(time.time() - job["current_step_start"])
    if job["phase"] == "done" and job.get("result"):
        snap.update(job["result"])
    elif job["phase"] == "error":
        snap["error"] = job.get("error") or "Analysis failed"
    return snap


# ---------------------------------------------------------------------------
# YouTube URL validation & tracking-parameter stripping.
# ---------------------------------------------------------------------------
_ALLOWED_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def clean_video_url(url):
    """Validate a YouTube URL, keep only the video id and optional start time."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https"):
        return None
    host = parsed.netloc.lower().partition(":")[0]
    if host.startswith("www."):
        host = host[4:]
    if host not in _ALLOWED_HOSTS:
        return None

    query = parse_qs(parsed.query)
    t = query.get("t", [""])[0]

    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    else:
        video_id = query.get("v", [""])[0]
    if not _VIDEO_ID_RE.match(video_id):
        return None

    if host == "youtu.be":
        return f"https://youtu.be/{video_id}" + (f"?t={t}" if t else "")
    return f"https://www.youtube.com/watch?v={video_id}" + (f"&t={t}" if t else "")


# ---------------------------------------------------------------------------
# Startup verification: binaries + model files on disk (auto-download if on).
# This replaces the old HTTP-reachability checks: on a 16 GB Mac we must NOT
# require Whisper and the LLM servers to be running at startup, since they must
# never both be loaded. We instead ensure binaries exist and models are on disk.
# ---------------------------------------------------------------------------
def verify_services():
    cfg = ModelConfig()
    checks = CONFIG.get("startup_checks", {})
    if not checks.get("enabled", True):
        return []

    problems = []
    svc = CONFIG.get("services", {})
    local_whisper = svc.get("local_whisper", True)
    local_llm = svc.get("local_llm", True)

    # 1. Required binaries present on PATH / disk. A remote service does not
    #    need its binary on this machine — only ffmpeg/yt-dlp are always local.
    binaries = ["ffmpeg", "yt-dlp"]
    if local_whisper or local_llm:
        binaries += required_binaries(cfg)
    seen = set()
    for binary in binaries:
        if binary in seen:
            continue
        seen.add(binary)
        if not _binary_available(binary):
            problems.append(
                f"required binary '{binary}' not found on PATH. {_brew_hint(binary)}"
            )

    # 2. Models on disk (download if AUTO_DOWNLOAD_MODELS=true, else report).
    #    Remote services host their own models, so skip that side entirely.
    def _check_model(label, ensure_fn):
        try:
            ensure_fn(cfg)
        except ModelMissingError as e:
            problems.append(str(e))
        except Exception as e:
            problems.append(f"could not prepare {label} model: {e}")

    if local_whisper:
        _check_model("Whisper", model_manager.ensure_whisper_model)
    else:
        problems.extend(_check_remote("Whisper", CONFIG["whisper"]))
    if local_llm:
        _check_model("LLM", model_manager.ensure_llm_model)
    else:
        problems.extend(_check_remote("LLM", CONFIG["llm"]))

    return problems


def _check_remote(label, endpoint_cfg):
    """Best-effort reachability probe for a remote service (non-fatal warning).

    A remote server may legitimately be slow to come up, so this reports a
    warning rather than blocking startup.
    """
    host = endpoint_cfg.get("host")
    port = endpoint_cfg.get("port")
    url = f"http://{host}:{port}/"
    try:
        resp = requests.get(url, timeout=3)
        if resp.status_code < 500:
            return []
    except Exception:
        pass
    return [
        f"warning: remote {label} server at {host}:{port} is not responding yet "
        f"(jobs will fail until it is up)"
    ]


def _brew_hint(binary):
    map_ = {
        "whisper-cli": "Install with: brew install whisper-cpp",
        "whisper-server": "Install with: brew install whisper-cpp",
        "llama-server": "Install with: brew install llama.cpp",
        "ollama": "Install with: brew install ollama",
        "ffmpeg": "Install with: brew install ffmpeg",
        "yt-dlp": "Install with: brew install yt-dlp",
    }
    return map_.get(binary, "Install it via Homebrew.")


# ---------------------------------------------------------------------------
# Audio download (Phase 1 — neither Whisper nor the LLM needs to be loaded).
# ---------------------------------------------------------------------------
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

AUDIO_CONTENT_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
}


def download_audio(url):
    audio_filename = f"audio_{uuid.uuid4().hex}"
    audio_path = os.path.join(UPLOAD_FOLDER, audio_filename)

    whisper_cfg = CONFIG["whisper"]
    audio_format = whisper_cfg.get("audio_format", "wav")
    audio_bitrate = whisper_cfg.get("audio_bitrate", "64k")

    post_args = ["-ar", "16000", "-ac", "1"]
    if audio_format != "wav":
        post_args += ["-b:a", audio_bitrate]

    max_seconds = MAX_VIDEO_MINUTES * 60

    def limit_filter(info, incomplete=False):
        if info.get("is_live"):
            return "Live streams are not supported."
        duration = info.get("duration")
        if duration and MAX_VIDEO_MINUTES > 0 and duration > max_seconds:
            return (
                f"Video is too long ({round(duration / 60)} min); "
                f"the limit is {MAX_VIDEO_MINUTES} min."
            )
        return None

    ydl_opts = {
        "format": "bestaudio",
        "outtmpl": audio_path,
        "postprocessor_args": post_args,
        "match_filter": limit_filter,
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": audio_format},
        ],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True) or {}
            title = info.get("title", "Unknown Title")

        audio_file = f"{audio_path}.{audio_format}"
        if not os.path.exists(audio_file):
            duration = info.get("duration")
            if info.get("is_live"):
                reason = "Live streams are not supported."
            elif duration and MAX_VIDEO_MINUTES > 0 and duration > max_seconds:
                reason = (
                    f"Video is too long ({round(duration / 60)} min); "
                    f"the limit is {MAX_VIDEO_MINUTES} min."
                )
            else:
                reason = "The video could not be downloaded."
            raise yt_dlp.utils.DownloadError(reason)
    except Exception:
        for leftover in glob.glob(audio_path + "*"):
            try:
                os.remove(leftover)
            except OSError:
                pass
        raise

    # The video's length is what a viewer would have spent watching it; the
    # pipeline reports it alongside the processing time so the UI can show a
    # "time saved vs. watching" factor.
    video_duration = info.get("duration")
    return audio_file, title, video_duration


# ---------------------------------------------------------------------------
# Transcription (Phase 2 — MANAGER guarantees the LLM is unloaded first).
# ---------------------------------------------------------------------------
def transcribe(audio_path):
    # Sequential memory budget: MANAGER.stop_llm() runs before whisper-cli,
    # so Whisper's RAM is fully available and freed on process exit.
    transcript = MANAGER.run_whisper(audio_path)
    return transcript


# ---------------------------------------------------------------------------
# Summary / JSON formatting helpers.
# ---------------------------------------------------------------------------
_ABBREVIATIONS = (
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.",
    "e.g.", "i.e.", "u.s.", "u.k.", "d.c.", "inc.", "ltd.", "corp.", "sen.",
    "rep.", "gov.", "gen.", "col.", "lt.", "sgt.", "no.", "fig.",
)


def _split_sentences(text):
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    merged = []
    for part in parts:
        if merged:
            prev = merged[-1]
            stripped = part.lstrip(' "\'“”‘’«»([')
            starts_upper = bool(stripped) and stripped[0].isupper()
            abbrev = re.search(r"(?:\b[A-Za-z]\.){2,}$", prev) or any(
                prev.lower().endswith(a) for a in _ABBREVIATIONS
            )
            if not starts_upper or abbrev:
                merged[-1] = prev + " " + part
                continue
        merged.append(part)
    return merged


_CONTROL_TOKENS = re.compile(
    r"<\|[^|>]*\|>|\[/?INST\]|\[/?SYS\]|<<SYS>>|<</SYS>>"
)


def _strip_control_tokens(text):
    return _CONTROL_TOKENS.sub("", text)


def format_summary(text, target_chars=480):
    """Break a single-wall-of-text summary into readable paragraphs."""
    text = (text or "").strip()
    if not text or "\n" in text:
        return text
    sentences = _split_sentences(text)
    if len(sentences) < 2:
        return text
    paragraphs = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > target_chars:
            paragraphs.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs)


def _auto_close_json(s):
    """Append the closing brackets a streamed response was cut off before emitting.

    Tracks nesting while respecting JSON strings and escapes, closes an open
    string, strips a dangling comma, then emits the remaining closers in reverse.
    Returns the input unchanged if it is already balanced.
    """
    stack = []
    in_str = esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack and ((ch == "}" and stack[-1] == "{") or (ch == "]" and stack[-1] == "[")):
                stack.pop()
    if in_str:
        s = s + '"'
    s = s.rstrip()
    if s.endswith(","):
        s = s[:-1]
    for opener in reversed(stack):
        s += "}" if opener == "{" else "]"
    return s


def _extract_json_object(text):
    """Return the first balanced JSON object in ``text`` (prose/fences tolerated).

    If the object is truncated (no matching ``}``), it is auto-closed so a
    response cut off mid-generation still parses into the real fields.
    """
    cleaned = text.replace("```json", "").replace("```", "")
    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = esc = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start:i + 1]
    # Reached the end without closing → truncated reply; repair it.
    return _auto_close_json(cleaned[start:])


def parse_llm_json(content):
    """Parse the LLM's structured JSON, tolerating fences, prose, and truncation.

    A streamed reply that was cut off before its closing brace is auto-repaired;
    if that still fails, individual keys are rescued with a regex so the UI never
    shows raw JSON.
    """
    candidate = _extract_json_object(content)
    if candidate is not None:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Per-key rescue from the raw text (works on partial/truncated output).
    out = {}
    m = re.search(r'"value_rating"\s*:\s*(-?\d+)', content)
    if m:
        out["value_rating"] = int(m.group(1))
    m = re.search(r'"clickbait_judgment"\s*:\s*"((?:[^"\\]|\\.)*)"', content)
    if m:
        out["clickbait_judgment"] = m.group(1)
    m = re.search(r'"extensive_summary"\s*:\s*\[(.*?)(?:\]|\Z)', content, re.DOTALL)
    if m:
        items = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
        if items:
            out["extensive_summary"] = items
    if out:
        out.setdefault("clickbait_judgment", "")
        out.setdefault("value_rating", "N/A")
        out.setdefault("extensive_summary", "")
        return out

    # Nothing recoverable: never leak raw JSON into the UI.
    return {
        "clickbait_judgment": "Could not parse the model's response.",
        "value_rating": "N/A",
        "extensive_summary": content.strip()[:2000],
    }


# ---------------------------------------------------------------------------
# Summarization (Phase 3 — load LLM after Whisper's RAM is freed).
# ---------------------------------------------------------------------------
def _trim_transcript(text, max_chars):
    """Keep the start and end of a long transcript (a summary needs the video's
    arc), dropping only the middle with a marker. No-op when within budget."""
    if not max_chars or len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n[... transcript middle omitted for length ...]\n" + text[-tail:]


def _apply_anti_repetition(payload, llm):
    """Add OpenAI-compatible anti-repetition penalties to a non-streaming payload.

    Long-form generation on small GGUF models degenerates into a repetition
    loop (the same sentence emitted dozens of times). The penalties push the
    sampler away from already-produced tokens; we only add them when they differ
    from the OpenAI default (0.0 / 1.0) so a config that disables them sends
    nothing extra. llama.cpp honours these fields and ignores unknown ones."""
    for key in ("repetition_penalty", "frequency_penalty", "presence_penalty"):
        val = llm.get(key)
        if val is None:
            continue
        # Skip the OpenAI defaults so a disabled config stays byte-identical.
        default = 1.0 if key == "repetition_penalty" else 0.0
        try:
            if abs(float(val) - default) > 1e-9:
                payload[key] = float(val)
        except (TypeError, ValueError):
            pass
    return payload


def _dedup_repeated_lines(text):
    """Salvage output that fell into a repetition loop (a small GGUF model
    emitting the same sentence over and over).

    Sampling penalties reduce the chance of a loop, but they can't guarantee
    one never happens, so this is the safety net applied to the long-form
    summary: the *first* copy of a repeated unit is kept and the rest dropped.

    Two passes, in order:
      1. Collapse runs of *consecutive* near-duplicate lines (the typical loop
         shape) down to a single line.
      2. For long lines (>= 20 chars — long enough to be a real sentence, so we
         don't touch short section headings) that still appear 3+ times total,
         keep only the first occurrence. This catches loops separated by blank
         lines that pass 1 misses.

    Blank lines and short lines are left alone, so real bullet structure and
    headings survive."""
    if not text:
        return text

    def _norm(line):
        # Drop leading markdown/heading/bullet markers, lower-case, squash
        # whitespace, and strip trailing punctuation so "- Foo." and "foo"
        # compare equal.
        s = re.sub(r"^\s*#{1,6}\s*", "", line)          # markdown headings
        s = re.sub(r"^\s*[-*]\s+", "", s)               # leading bullet
        s = s.strip().lower()
        s = re.sub(r"\s+", " ", s)
        return s.rstrip(".,;:!?")

    lines = text.splitlines()

    # Pass 1: collapse consecutive near-duplicates (compare on a normalized key).
    collapsed = []
    prev_key = None
    for line in lines:
        if line.strip() == "":
            # Keep blank lines but don't let them break a loop: compare against
            # the last *non-blank* key seen, so "X\n\nX\n\nX" still collapses.
            collapsed.append(line)
            continue
        key = _norm(line)
        if key == prev_key:
            continue
        collapsed.append(line)
        prev_key = key

    # Pass 2: drop over-repeated long lines (loop separated by blanks).
    counts = {}
    for line in collapsed:
        if line.strip() and len(_norm(line)) >= 20:
            counts[_norm(line)] = counts.get(_norm(line), 0) + 1

    out = []
    seen_long = set()
    for line in collapsed:
        if line.strip() and len(_norm(line)) >= 20:
            key = _norm(line)
            if counts.get(key, 0) >= 3:
                if key in seen_long:
                    continue
                seen_long.add(key)
        out.append(line)

    # Collapse the trailing run of blank lines a dropped loop leaves behind.
    result = "\n".join(out).rstrip()
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result


def _strip_bullet(item):
    """Remove a leading markdown bullet/number marker from a summary item so the
    UI never renders a doubled prefix like '- - Bill Gates...'."""
    s = str(item).strip()
    s = re.sub(r"^\s*[-*]\s+", "", s)              # "- foo" / "* foo"
    s = re.sub(r"^\s*\d+\.\s+", "", s)             # "1. foo"
    return s.strip()


def _strip_part_markers(text):
    """Remove leaked map-reduce part labels from a long-form summary.

    The map-reduce pipeline joins chunk digests with '[Part i of N]' headers; a
    weaker model sometimes echoes them back as section labels ('Part 1:', '- **Part
    1**:', '[Part 1 of 3]') instead of writing a continuous summary. This strips
    those labels (and a bullet-only 'Part N' line) without touching real headings."""
    if not text:
        return text
    # '[Part 1 of 3]' inline or standalone.
    text = re.sub(r"\[Part\s+\d+\s+of\s+\d+\]\s*", "", text)
    # A line that is only a part label (with any bullet/bold wrapper), e.g. '- **Part 1**:'.
    text = re.sub(r"^\s*[-*#*]*\s*(?:\*\*|__)?Part\s+\d+(?:\*\*|__)?\s*[:.\-–\s]*\s*$",
                  "", text, flags=re.M)
    # A leading inline part label: '- **Part 1**: foo' -> '- foo', 'Part 1: foo' -> 'foo'.
    text = re.sub(r"^(\s*[-*]?\s*)(?:\*\*|__)?Part\s+\d+(?:\*\*|__)?\s*[:.\-–\s]+",
                  r"\1", text, flags=re.M)
    # Collapse blank lines a removed label line left behind.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _summarize_system_prompt(language):
    return (
        CONFIG["system_prompt"]
        + " The JSON keys must remain exactly as specified in English. "
        + f"Write the content of every value in {language}. "
        + "'value_rating' must stay a number out of 10. "
        + "Format 'extensive_summary' as a JSON array of 4-8 short bullet points "
        + "(1-3 sentences each); never return it as one continuous block of text. "
        + "Cover EVERY major topic or section of the video in order so the summary "
        + "is inclusive of the whole video, not just a few highlights. "
        + "Name concrete entities (people, places, dates, papers, numbers, named "
        + "techniques) by their actual name; NEVER leave a bare reference like 'this "
        + "event', 'it', or 'they', and do not turn rhetorical hype into summary points. "
        + "Each bullet must state a DISTINCT point; never restate the same list or "
        + "idea across bullets, and never pad or repeat. Emit ONLY the JSON object "
        + "and nothing after its closing brace."
    )


def _llm_report(transcript_text, language, preface=""):
    """One structured report call. Returns the raw OpenAI-style response envelope
    (the pipeline extracts choices[0].message.content). Assumes the LLM is already
    loaded (the caller holds the busy count)."""
    s_cfg = CONFIG["summarize"]
    llm = CONFIG["llm"]
    llm_url = MANAGER.cfg.llm_chat_url

    # Safety net: a single-pass input must stay inside the model's context. In the
    # map-reduce path the input is already reduced below the budget, so this is a
    # no-op there; it only bites if a caller passes an oversized single blob.
    transcript_text = _trim_transcript(transcript_text, s_cfg["max_input_chars"])
    user_content = (preface + "\n\n" + transcript_text) if preface else transcript_text

    payload = {
        "model": llm["model"],
        "messages": [
            {"role": "system", "content": _summarize_system_prompt(language)},
            {"role": "user", "content": user_content},
        ],
        "temperature": llm.get("temperature", 0.2),
        # Give the model an explicit output budget. Without it some llama.cpp
        # builds apply a low default that can truncate the JSON reply mid-stream
        # (the "raw JSON in the UI" bug). Keep it modest so prompt + budget stays
        # inside the context window.
        "max_tokens": llm.get("max_tokens", 1024),
    }
    _apply_anti_repetition(payload, llm)
    if llm.get("chat_template_kwargs"):
        payload["chat_template_kwargs"] = llm["chat_template_kwargs"]

    resp = requests.post(
        llm_url, json=payload,
        headers={"Content-Type": "application/json"},
        timeout=llm.get("timeout", 300),
    )
    resp.raise_for_status()
    resp.encoding = "utf-8"
    return resp.json()


def _chunk_system_prompt(language):
    """System prompt for condensing a transcript excerpt (compact map-reduce).
    The 'condensing' marker is relied on by tests to distinguish a chunk call
    from a report call."""
    return (
        "You are condensing an excerpt of a video transcript into a compact factual "
        "digest that a later step combines with other excerpts to summarize the whole "
        "video. Summarize ONLY the excerpt given below. Capture every distinct main "
        "idea, claim, example, number, and named entity. Name concrete entities "
        "(people, places, dates, papers, numbers, named techniques) by their actual "
        "name rather than pronouns; NEVER leave a bare deictic reference such as 'this "
        "event', 'this paper', 'this section', 'it', or 'they' — replace it with the "
        "concrete name when identifiable, otherwise a clear descriptive label. Skip "
        "rhetorical hype and promotional framing. "
        f"Write 3-8 short bullet points (one line each) in {language}. Do not repeat, "
        "do not add commentary. Output only the bullet list."
    )


def _deep_chunk_system_prompt(language):
    """System prompt for condensing an excerpt into a DETAILED digest (long-form
    map-reduce). Also carries the 'condensing' marker for tests."""
    return (
        "You are condensing an excerpt of a video transcript into a DETAILED factual "
        "digest that a later step combines with other excerpts to write a comprehensive "
        "summary of the whole video. Summarize ONLY the excerpt below. Capture every "
        "distinct main idea, sub-point, claim, example, number, name, and definition. "
        "Name concrete entities (people, places, dates, papers, numbers, named "
        "techniques) by their actual name rather than pronouns; NEVER leave a bare "
        "deictic reference such as 'this event', 'this paper', 'this section', 'it', or "
        "'they' — replace it with the concrete name when identifiable, otherwise a "
        "clear descriptive label. Skip rhetorical hype and promotional framing; capture "
        "factual claims, examples and mechanisms. Keep the excerpt's order. Write short "
        f"'-' bullets (one line each) in {language}. Be thorough, do not skip topics, "
        "do not add commentary. Output only the bullet list."
    )


def _llm_chunk(excerpt, language):
    """Condense one transcript excerpt into a compact factual bullet digest (plain
    text, no JSON). The LLM must already be loaded."""
    s_cfg = CONFIG["summarize"]
    llm = CONFIG["llm"]
    llm_url = MANAGER.cfg.llm_chat_url

    system = _chunk_system_prompt(language)
    payload = {
        "model": llm["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": excerpt},
        ],
        "temperature": llm.get("temperature", 0.2),
        "max_tokens": s_cfg["chunk_max_tokens"],
    }
    _apply_anti_repetition(payload, llm)
    if llm.get("chat_template_kwargs"):
        payload["chat_template_kwargs"] = llm["chat_template_kwargs"]

    resp = requests.post(
        llm_url, json=payload,
        headers={"Content-Type": "application/json"},
        timeout=llm.get("timeout", 300),
    )
    resp.raise_for_status()
    resp.encoding = "utf-8"
    body = resp.json()
    choices = body.get("choices") or [{}]
    return _dedup_repeated_lines((choices[0].get("message") or {}).get("content", "").strip())


def _split_chunks(text, chunk_chars, overlap):
    """Split long text into overlapping chunks, snapping chunk ends to a sentence
    boundary when possible (so a point isn't cut mid-sentence)."""
    text = text.strip()
    n = len(text)
    if n <= chunk_chars:
        return [text]
    chunks = []
    start = 0
    sent_ends = ".!?\n"
    snap_lookback = min(400, chunk_chars // 4) or 1
    while start < n:
        end = start + chunk_chars
        if end < n:
            # Snap back to a sentence boundary within the last `snap_lookback` chars.
            window = text[end - snap_lookback:end]
            pos = max((window.rfind(c) for c in sent_ends), default=-1)
            if pos >= 0:
                end = end - snap_lookback + pos + 1
        chunks.append(text[start:end].strip())
        # Advance leaving `overlap` chars of context from this chunk.
        advance = (end - start) - overlap
        if advance <= 0:
            advance = max(1, chunk_chars // 2)  # force forward progress
        start += advance
        if start >= n:
            break
    return [c for c in chunks if c]


def _join_chunk_summaries(summaries):
    total = len(summaries)
    parts = []
    for i, s in enumerate(summaries, 1):
        s = (s or "").strip()
        if s:
            parts.append(f"[Part {i} of {total}]\n{s}")
    return "\n\n".join(parts)


def summarize(transcript_text, language="English"):
    """Produce the clickbait evaluation + summary JSON report.

    Short transcripts (<= summarize.max_input_chars) use a single LLM pass.
    Longer transcripts use map-reduce: split into overlapping chunks -> condense
    each chunk -> roll the condensates up (recursively if still too long) -> one
    final report over a digest that covers the WHOLE video. This keeps long videos
    (1h+) inside the model's context *without* silently dropping the middle.

    Returns the OpenAI-style envelope (pipeline reads choices[0].message.content);
    for the map-reduce path the envelope also carries `_digest`, a full-coverage
    sequential summary of the entire video that chat reuses for long videos.
    """
    s_cfg = CONFIG["summarize"]
    budget = s_cfg["max_input_chars"]

    # Hold the LLM busy across every chunk + the final roll-up so it stays loaded
    # (no repeated load/unload) and the idle watchdog can't evict it mid-job.
    MANAGER.use_llm()
    try:
        if len(transcript_text) <= budget:
            return _llm_report(transcript_text, language)

        # Long path: map-reduce until the condensed text fits a single report pass.
        level = transcript_text
        rounds = 0
        while len(level) > budget and rounds < s_cfg["max_reduce_rounds"]:
            chunks = _split_chunks(level, s_cfg["chunk_chars"], s_cfg["chunk_overlap_chars"])
            if len(chunks) <= 1:
                break  # cannot make further progress; fall back to single pass
            summaries = [_llm_chunk(c, language) for c in chunks]
            level = _join_chunk_summaries(summaries)
            rounds += 1

        report = _llm_report(
            level, language,
            preface=(
                "The text below is a condensed, sequential digest of the ENTIRE video "
                "(every part has been summarized, including the middle). Produce the "
                "evaluation report for the WHOLE video. Do NOT echo structural labels "
                "such as 'Part 1' or '[Part 1 of 3]' from the digest."
            ),
        )
        if isinstance(report, dict):
            report["_digest"] = level  # full-coverage digest for chat
        return report
    finally:
        MANAGER.release_llm()


# ---------------------------------------------------------------------------
# On-demand detailed (long-form) summary.
#
# The report above is deliberately compact (a few bullets). When a viewer likes
# a video and wants to revisit it thoroughly, the UI offers a "detailed summary"
# button that runs THIS: a long-form, inclusive summary built from the FULL
# transcript (single pass when it fits, otherwise a richer map-reduce). It
# returns plain markdown-ish text (no JSON), so it sidesteps the structured-parse
# path entirely and can be as long as the output budget allows.
# ---------------------------------------------------------------------------
def _deep_system_prompt(language):
    return (
        "You are writing a comprehensive summary of a YouTube video for a viewer who "
        "found it valuable and wants to revisit it thoroughly. This is a long-form "
        "recap that must be MUCH more thorough and longer than a quick overview: cover "
        "EVERY major topic, section, argument, sub-point, example, number, and named "
        "entity in the order they appear, and explain each in a full sentence or two "
        "rather than a single phrase. Be complete and faithful to the transcript; never "
        "invent facts or add commentary. Name every concrete entity explicitly — people, "
        "places, dates, papers, numbers, and named techniques — and NEVER leave a vague "
        "reference such as 'this event', 'this paper', 'this section', 'they', or 'it' "
        "without naming what it refers to; if the source names an event or work, repeat "
        "its actual name. Do not paraphrase rhetorical hype or promotional framing into "
        "the summary. Organize the result into clear sections with short headings, using "
        "'-' bullets (2-6 per section); develop each section fully and do NOT stop early "
        "— depth and completeness matter far more than brevity here. "
        f"Write the summary in {language}. Output plain text only (no JSON, no code fences)."
    )


def _llm_deep_report(transcript_text, language, preface=""):
    """One long-form report call returning the assistant content as plain text.
    Assumes the LLM is already loaded (the caller holds the busy count)."""
    s_cfg = CONFIG["summarize"]
    llm = CONFIG["llm"]
    llm_url = MANAGER.cfg.llm_chat_url
    # Safety net: keep the single-pass input inside the context. In the map-reduce
    # path the input is already reduced, so this only bites an oversized blob.
    transcript_text = _trim_transcript(transcript_text, s_cfg["max_input_chars"])
    user_content = (preface + "\n\n" + transcript_text) if preface else transcript_text
    payload = {
        "model": llm["model"],
        "messages": [
            {"role": "system", "content": _deep_system_prompt(language)},
            {"role": "user", "content": user_content},
        ],
        "temperature": llm.get("temperature", 0.2),
        "max_tokens": llm.get("deep_max_tokens", 3072),
    }
    _apply_anti_repetition(payload, llm)
    if llm.get("chat_template_kwargs"):
        payload["chat_template_kwargs"] = llm["chat_template_kwargs"]
    resp = requests.post(
        llm_url, json=payload,
        headers={"Content-Type": "application/json"},
        timeout=llm.get("timeout", 300),
    )
    resp.raise_for_status()
    resp.encoding = "utf-8"
    body = resp.json()
    choices = body.get("choices") or [{}]
    return _dedup_repeated_lines((choices[0].get("message") or {}).get("content", "").strip())


def _llm_deep_chunk(excerpt, language):
    """Condense one excerpt into a DETAILED factual digest (richer than the
    compact chunk used for the report), keeping examples/numbers/names. Plain
    text; the LLM must already be loaded."""
    s_cfg = CONFIG["summarize"]
    llm = CONFIG["llm"]
    llm_url = MANAGER.cfg.llm_chat_url
    system = _deep_chunk_system_prompt(language)
    payload = {
        "model": llm["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": excerpt},
        ],
        "temperature": llm.get("temperature", 0.2),
        "max_tokens": s_cfg["deep_chunk_max_tokens"],
    }
    _apply_anti_repetition(payload, llm)
    if llm.get("chat_template_kwargs"):
        payload["chat_template_kwargs"] = llm["chat_template_kwargs"]
    resp = requests.post(
        llm_url, json=payload,
        headers={"Content-Type": "application/json"},
        timeout=llm.get("timeout", 300),
    )
    resp.raise_for_status()
    resp.encoding = "utf-8"
    body = resp.json()
    choices = body.get("choices") or [{}]
    return _dedup_repeated_lines((choices[0].get("message") or {}).get("content", "").strip())


def deep_summary(transcript_text, language="English"):
    """Produce a long-form, inclusive summary of the whole video (plain text).

    Mirrors summarize()'s budget logic: short transcripts use one detailed pass
    over the full transcript; longer ones use a richer map-reduce (detailed chunk
    digests rolled up into one long-form report) so the middle is never dropped.
    Assumes the caller holds a pipeline slot; loads/unloads the LLM itself.
    """
    s_cfg = CONFIG["summarize"]
    budget = s_cfg["max_input_chars"]
    MANAGER.use_llm()
    try:
        if len(transcript_text) <= budget:
            return _llm_deep_report(transcript_text, language)
        level = transcript_text
        rounds = 0
        while len(level) > budget and rounds < s_cfg["max_reduce_rounds"]:
            chunks = _split_chunks(level, s_cfg["chunk_chars"], s_cfg["chunk_overlap_chars"])
            if len(chunks) <= 1:
                break
            summaries = [_llm_deep_chunk(c, language) for c in chunks]
            level = _join_chunk_summaries(summaries)
            rounds += 1
        return _strip_part_markers(_llm_deep_report(
            level, language,
            preface=(
                "The text below is a detailed, sequential digest of the ENTIRE video "
                "(every part, including the middle). Write the comprehensive summary "
                "for the WHOLE video, covering all topics in order. Resolve any vague "
                "references ('this event', 'this paper', 'it', 'they') into the concrete "
                "names used elsewhere in the digest, and name every entity by its actual "
                "name. Do NOT echo structural labels such as 'Part 1' or '[Part 1 of 3]' "
                "from the digest — write one continuous summary."
            ),
        ))
    finally:
        MANAGER.release_llm()


def cleanup(audio_path):
    if audio_path and os.path.exists(audio_path):
        os.remove(audio_path)


# ---------------------------------------------------------------------------
# Chat sessions.
# ---------------------------------------------------------------------------
SESSIONS = OrderedDict()
_sessions_lock = threading.Lock()


def create_session(title, transcript, judgment, rating, summary,
                   language="English", url="", total_time=0, video_duration=None,
                   digest=None):
    chat_cfg = CONFIG.get("chat", {})
    max_sessions = chat_cfg.get("max_sessions", 25)

    with _sessions_lock:
        while len(SESSIONS) >= max_sessions:
            SESSIONS.popitem(last=False)

        session_id = uuid.uuid4().hex
        SESSIONS[session_id] = {
            "title": title,
            "url": url,
            "total_time": total_time,
            "video_duration": video_duration,
            "transcript": transcript,
            # Full-coverage sequential digest of the whole video (set for long
            # videos via map-reduce). Chat reuses it when the raw transcript is
            # too long to fit the context window.
            "digest": digest,
            "judgment": judgment,
            "rating": rating,
            "summary": summary,
            "language": language,
            "messages": [],
        }
    return session_id


def build_chat_context(session):
    chat_cfg = CONFIG.get("chat", {})
    parts = [f'Video title: "{session["title"]}"']
    if chat_cfg.get("include_transcript", True):
        transcript = session["transcript"]
        max_chars = chat_cfg.get("max_transcript_chars")
        digest = session.get("digest")
        too_long = max_chars and len(transcript) > max_chars
        # For long videos the raw transcript can't fit the chat window — the first
        # slice alone would blind the model to everything after ~the first minutes.
        # If a full-coverage digest exists (map-reduce produced it for the whole
        # video), use it: it summarises start, middle AND end compactly.
        if (too_long and digest
                and chat_cfg.get("prefer_digest_for_long", True)):
            if max_chars and len(digest) > max_chars:
                digest = _trim_transcript(digest, max_chars)
            parts.append(
                "FULL VIDEO DIGEST (sequential coverage of the ENTIRE video, "
                "including the middle — treat it as authoritative for parts you "
                "do not see verbatim):\n" + digest
            )
        elif too_long:
            parts.append("VIDEO TRANSCRIPT:\n" + transcript[:max_chars] + "\n[transcript truncated]")
        else:
            parts.append("VIDEO TRANSCRIPT:\n" + transcript)
    parts.append(
        "EVALUATION REPORT:\n"
        f"Clickbait judgment: {session['judgment']}\n"
        f"Value rating: {session['rating']}/10\n"
        f"Extensive summary:\n{session['summary']}"
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Web search (SSRF-safe: DuckDuckGo + Wikipedia, public hosts only).
# ---------------------------------------------------------------------------
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_REST = "https://en.wikipedia.org/api/rest_v1/page/summary/"
SEARCH_UA = "Mozilla/5.0 (compatible; yt-watcher/1.0)"
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_SCRIPT_RE = re.compile(r"(?is)<(script|style)[^>]*>.*?</\1>")


def _html_to_text(html_text, max_chars):
    text = _SCRIPT_RE.sub(" ", html_text)
    text = _TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()[:max_chars]


_MAX_FETCH_BYTES = 2_000_000


def _host_is_public(host):
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError):
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
        except ValueError:
            return False
        if not ip.is_global:
            return False
    return True


def _fetch_page_text(url, timeout, max_chars, max_redirects=3):
    for _ in range(max_redirects + 1):
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return ""
        if not _host_is_public(parsed.hostname):
            return ""
        try:
            resp = requests.get(
                url, timeout=timeout, headers={"User-Agent": SEARCH_UA},
                stream=True, allow_redirects=False,
            )
        except requests.exceptions.RequestException:
            return ""
        try:
            if resp.is_redirect:
                location = resp.headers.get("Location")
                if not location:
                    return ""
                url = urljoin(url, location)
                continue
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "").lower()
            if "html" in ctype:
                raw = resp.raw.read(_MAX_FETCH_BYTES, decode_content=True)
                decoded = raw.decode(resp.encoding or "utf-8", errors="replace")
                return _html_to_text(decoded, max_chars)
            if "json" not in ctype and ("text" in ctype or "xml" in ctype):
                raw = resp.raw.read(_MAX_FETCH_BYTES, decode_content=True)
                decoded = raw.decode(resp.encoding or "utf-8", errors="replace")
                return _WS_RE.sub(" ", decoded).strip()[:max_chars]
            return ""
        except requests.exceptions.RequestException:
            return ""
        finally:
            resp.close()
    return ""


# Prioritized list of ddgs backends. The library's default "auto" rotates engines
# and frequently lands on the DuckDuckGo HTML endpoint, which is anti-bot-prone and
# raises "No results found." even when results exist. Treating that as fatal made
# web search silently empty. We instead try each engine in order and return the
# first that yields hits, so one blocked/empty engine never sinks the whole search.
SEARCH_BACKENDS = ("duckduckgo", "bing", "yandex")


def _search_web_engines(query, cfg):
    results = []
    last_error = None
    for backend in SEARCH_BACKENDS:
        try:
            items = list(DDGS().text(
                query, max_results=cfg.get("ddg_max_results", 5), backend=backend
            ))
        except Exception as e:  # ddgs raises DDGSException("No results found.")
            last_error = e
            continue
        for item in items:
            url = item.get("href") or item.get("url") or ""
            if url:
                results.append({"title": item.get("title", ""), "url": url,
                                "text": item.get("body", "")})
        if results:  # first engine that actually returns hits wins
            break
    # Only surface an error if every backend failed outright (not merely empty).
    if not results and last_error is not None:
        raise last_error

    max_chars = cfg.get("max_page_chars", 2000)
    for res in results[: cfg.get("fetch_pages", 2)]:
        page_text = _fetch_page_text(res["url"], cfg.get("timeout", 15), max_chars)
        if page_text:
            res["text"] = (res["text"] + "\n" + page_text).strip()
    return results


def _search_wikipedia(query, cfg):
    timeout = cfg.get("timeout", 15)
    try:
        resp = requests.get(
            WIKI_API,
            params={
                "action": "query", "list": "search", "srsearch": query,
                "format": "json", "srlimit": cfg.get("wiki_max_results", 3),
            },
            timeout=timeout, headers={"User-Agent": SEARCH_UA},
        )
        resp.raise_for_status()
        hits = resp.json().get("query", {}).get("search", [])
    except (requests.exceptions.RequestException, ValueError):
        return []

    results = []
    for hit in hits:
        title = hit.get("title", "")
        if not title:
            continue
        try:
            s = requests.get(
                WIKI_REST + title.replace(" ", "_"),
                timeout=timeout, headers={"User-Agent": SEARCH_UA},
            )
            if not s.ok:
                continue
            data = s.json()
            extract = (data.get("extract") or "").strip()
            if not extract:
                continue
            url = (
                data.get("content_urls", {}).get("desktop", {}).get("page")
                or f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            )
            results.append({
                "title": f"{title} (Wikipedia)",
                "url": url,
                "text": extract[: cfg.get("max_page_chars", 2000)],
            })
        except (requests.exceptions.RequestException, ValueError):
            continue
    return results


def search_web(query):
    cfg = CONFIG.get("search", {})
    if not cfg.get("enabled", True):
        return [], "web search is disabled in the configuration"

    results = []
    warnings = []
    try:
        results.extend(_search_web_engines(query, cfg))
    except Exception as e:
        warnings.append(f"Web search failed: {e}")
    try:
        results.extend(_search_wikipedia(query, cfg))
    except Exception as e:
        warnings.append(f"Wikipedia search failed: {e}")

    seen = set()
    deduped = []
    for res in results:
        if res["url"] in seen:
            continue
        seen.add(res["url"])
        deduped.append(res)

    if not deduped and warnings:
        return [], "; ".join(warnings)
    return deduped, "; ".join(warnings) if warnings else None


def format_search_block(query, results):
    parts = [f'WEB SEARCH RESULTS (user enabled web search) for query: "{query}"']
    for i, res in enumerate(results, 1):
        parts.append(f"[{i}] {res['title']} — {res['url']}\n{res['text']}")
    return "\n\n".join(parts)


def refine_search_query(session, message):
    """Refine a vague chat question into one concrete search query using the LLM.

    The LLM must already be loaded by the caller (chat_endpoint acquires it)."""
    llm_url = MANAGER.cfg.llm_chat_url
    search_cfg = CONFIG.get("search", {})
    context = (
        f'Video title: "{session["title"]}"\n'
        f"Video summary: {str(session['summary'])[:3000]}"
    )
    payload = {
        "model": CONFIG["llm"]["model"],
        "messages": [
            {
                "role": "system",
                "content": (
                    "You turn a user's question about a video into a single web search query. "
                    "Use the video context to resolve every pronoun and vague reference (song title, "
                    "artist, person, film, year) into concrete names. Write ONE concise keyword query "
                    "of at most 12 words in English, regardless of the language of the user's question. "
                    "Reply with ONLY the query: no quotes, no trailing punctuation, no explanations."
                ),
            },
            {"role": "user", "content": f"{context}\n\nUser question: {message}"},
        ],
        "temperature": 0.1,
        "max_tokens": search_cfg.get("refine_max_tokens", 40),
    }
    if CONFIG["llm"].get("chat_template_kwargs"):
        payload["chat_template_kwargs"] = CONFIG["llm"]["chat_template_kwargs"]

    resp = requests.post(
        llm_url, json=payload,
        headers={"Content-Type": "application/json"}, timeout=30,
    )
    resp.raise_for_status()
    query = resp.json()["choices"][0]["message"]["content"].strip().strip('"').strip("'").strip()
    query = query.splitlines()[0].strip() if query else ""
    return query or message


# ---------------------------------------------------------------------------
# Routes.
# ---------------------------------------------------------------------------
@app.route("/chat", methods=["POST"])
def chat_endpoint():
    data = request.get_json() or {}
    session_id = data.get("session_id", "")
    message = (data.get("message") or "").strip()

    if not message:
        return jsonify({"error": "No message provided"}), 400

    chat_cfg = CONFIG.get("chat", {})
    max_message_chars = int(chat_cfg.get("max_message_chars", 4000))
    if len(message) > max_message_chars:
        return jsonify({"error": f"Message too long (max {max_message_chars} characters)"}), 400

    with _sessions_lock:
        session = SESSIONS.get(session_id)
        if session is None:
            return jsonify({"error": "Session not found (expired or app restarted)"}), 404
        SESSIONS.move_to_end(session_id)

    llm = CONFIG["llm"]
    llm_url = MANAGER.cfg.llm_chat_url
    want_search = bool(data.get("web_search"))

    llm_messages = [
        {
            "role": "system",
            "content": chat_cfg.get("system_prompt", "You answer questions about a video.")
            + " Always reply in the same language the user's question is written in.",
        },
        {"role": "user", "content": build_chat_context(session)},
        *session["messages"],
        {"role": "user", "content": message},
    ]

    def generate():
        messages = list(llm_messages)
        resp = None
        # Load the LLM on demand (reloads it if an idle unload happened).
        try:
            MANAGER.use_llm()
        except Exception as e:
            yield f"data: {json.dumps({'error': f'Could not start LLM: {e}'})}\n\n"
            return
        try:
            if want_search:
                search_query = message
                if CONFIG.get("search", {}).get("refine_query", True):
                    try:
                        search_query = refine_search_query(session, message)
                    except Exception:
                        search_query = message
                yield f"data: {json.dumps({'search_query': search_query})}\n\n"

                search_results, search_warning = search_web(search_query)
                if search_warning:
                    yield f"data: {json.dumps({'warning': search_warning})}\n\n"
                if search_results:
                    sources = [{"title": r["title"], "url": r["url"]} for r in search_results]
                    yield f"data: {json.dumps({'sources': sources})}\n\n"
                    messages.insert(
                        len(messages) - 1,
                        {"role": "user", "content": format_search_block(message, search_results)},
                    )

            payload = {
                "model": llm["model"],
                "messages": messages,
                "temperature": chat_cfg.get("temperature", 0.4),
                "stream": True,
            }
            _apply_anti_repetition(payload, llm)
            if llm.get("chat_template_kwargs"):
                payload["chat_template_kwargs"] = llm["chat_template_kwargs"]

            collected = []
            resp = requests.post(
                llm_url, json=payload,
                headers={"Content-Type": "application/json"},
                stream=True, timeout=llm.get("timeout", 300),
            )
            resp.raise_for_status()
            resp.encoding = "utf-8"
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                chunk_data = line[len("data:"):].strip()
                if chunk_data == "[DONE]":
                    break
                try:
                    chunk = json.loads(chunk_data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or [{}]
                token = (choices[0].get("delta") or {}).get("content")
                if token:
                    token = _strip_control_tokens(token)
                    if token:
                        collected.append(token)
                        yield f"data: {json.dumps({'token': token})}\n\n"

            session["messages"].append({"role": "user", "content": message})
            session["messages"].append({"role": "assistant", "content": "".join(collected)})
            max_history = chat_cfg.get("max_history", 20)
            if len(session["messages"]) > max_history:
                session["messages"] = session["messages"][-max_history:]

            with _sessions_lock:
                if SESSIONS.get(session_id) is session:
                    SESSIONS.move_to_end(session_id)

            yield f"data: {json.dumps({'done': True})}\n\n"
        except requests.exceptions.RequestException as e:
            yield f"data: {json.dumps({'error': f'LLM request failed: {e}'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            if resp is not None:
                resp.close()
            MANAGER.release_llm()

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/")
def index():
    # Never let the browser cache the page: the UI logic is inline in this HTML,
    # so a stale cached page keeps running the OLD JavaScript after an update
    # (e.g. a new feature's rows silently never render). Always re-fetch.
    resp = make_response(
        render_template("index.html", languages=CONFIG.get("languages", ["English"]))
    )
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@app.route("/status")
def status_endpoint():
    job_id = request.args.get("job", "")
    with _jobs_lock:
        job = JOBS.get(job_id)
        snapshot = job_snapshot(job) if job else None
    if snapshot is None:
        return jsonify({"error": "unknown or expired job"}), 404
    return jsonify(snapshot)


@app.route("/report/<session_id>.pdf")
def report_pdf(session_id):
    with _sessions_lock:
        session = SESSIONS.get(session_id)
    if not session:
        return jsonify({"error": "Session not found (expired or app restarted)"}), 404

    try:
        pdf_bytes = build_report_pdf(session)
    except Exception as e:
        print(f"[pdf] failed to build report for {session_id}: {e}", flush=True)
        return jsonify({"error": f"Could not generate PDF: {e}"}), 500

    filename = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", str(session.get("title") or "report")).strip(" .")
    filename = (filename[:120] or "report") + ".pdf"
    resp = Response(pdf_bytes, mimetype="application/pdf")
    resp.headers["Content-Disposition"] = (
        'attachment; filename="report.pdf"; '
        f"filename*=UTF-8''{quote(filename)}"
    )
    return resp


def _run_pipeline(job_id, url, language):
    """Run download→transcribe→summarize in a worker thread.

    Stores the final result (or an error message) on the job dict so the
    client can poll /status. Holds a pipeline slot only while working, and
    loads Whisper and the LLM sequentially (never both in RAM).
    """
    job = JOBS.get(job_id)
    if job is None:
        return
    audio_path = None
    slot_acquired = False
    try:
        wait_for_slot(job_id)
        slot_acquired = True
        job["step_times"].append({"phase": "queued", "time": round(time.time() - job["start_time"])})

        # Phase 1 — Download (no models loaded).
        job["phase"] = "listening"
        job["current_step_start"] = time.time()
        set_job_detail(job_id, "Downloading audio…")
        audio_path, title, video_duration = download_audio(url)
        job["step_times"].append({"phase": "listening", "time": round(time.time() - job["current_step_start"])})

        # Phase 2 — Transcribe (Whisper only; LLM is unloaded first).
        job["phase"] = "analysing"
        job["current_step_start"] = time.time()
        set_job_detail(job_id, "Transcribing audio…")
        transcript = transcribe(audio_path)
        job["step_times"].append({"phase": "analysing", "time": round(time.time() - job["current_step_start"])})

        # Phase 3 — Evaluate/Summarize (LLM loaded after Whisper's RAM is freed).
        job["phase"] = "evaluating/summarizing"
        job["current_step_start"] = time.time()
        set_job_detail(job_id, "Analyzing with LLM…")
        llm_response = summarize(transcript, language)
        job["step_times"].append({"phase": "evaluating/summarizing", "time": round(time.time() - job["current_step_start"])})

        content = llm_response["choices"][0]["message"]["content"]
        # Full-coverage digest of the whole video, set by the map-reduce path for
        # long videos; chat reuses it so it can answer about the middle too.
        digest = llm_response.get("_digest") if isinstance(llm_response, dict) else None
        result = parse_llm_json(content)

        ext_summary = result.get("extensive_summary", "")
        if isinstance(ext_summary, list):
            # The model sometimes returns items that already carry a '- ' bullet.
            # Strip it first so we never render a doubled '- -' prefix, then add
            # our own single marker.
            ext_summary = "\n".join(
                f"- {_strip_bullet(item)}"
                for item in ext_summary
                if _strip_bullet(item)
            )
        ext_summary = format_summary(_dedup_repeated_lines(_strip_part_markers(str(ext_summary))))

        judgment = result.get("clickbait_judgment", "")
        if isinstance(judgment, list):
            judgment = "\n".join(str(item) for item in judgment)

        total_time = sum(s["time"] for s in job["step_times"] if s["phase"] != "queued")

        session_id = create_session(
            title, transcript, str(judgment), result.get("value_rating", ""),
            ext_summary, language, url=url, total_time=total_time,
            video_duration=video_duration, digest=digest,
        )

        job["phase"] = "done"
        set_job_detail(job_id, "Done")
        job["result"] = {
            "title": title,
            "clickbait_judgment": str(judgment),
            "value_rating": result.get("value_rating", ""),
            "extensive_summary": ext_summary,
            "session_id": session_id,
            "total_time": total_time,
            "video_duration": video_duration,
        }

    except TimeoutError as e:
        job["phase"] = "error"
        job["error"] = str(e)
    except requests.exceptions.RequestException as e:
        job["phase"] = "error"
        job["error"] = f"Server request failed: {str(e)}"
    except yt_dlp.utils.DownloadError as e:
        job["phase"] = "error"
        job["error"] = f"Failed to download video: {str(e)}"
    except Exception as e:
        job["phase"] = "error"
        job["error"] = str(e)
    finally:
        if slot_acquired:
            release_slot()
        job["finished_at"] = time.time()
        cleanup(audio_path)


@app.route("/summarize", methods=["POST"])
def summarize_endpoint():
    data = request.get_json() or {}
    raw_url = (data.get("url") or "").strip()
    language = valid_language(data.get("language", "English"))

    if not raw_url:
        return jsonify({"error": "No URL provided"}), 400
    url = clean_video_url(raw_url)
    if url is None:
        return jsonify(
            {"error": "Only YouTube video URLs are supported "
                       "(youtube.com/watch?v=... or youtu.be/...)"}
        ), 400

    job_id = (data.get("job_id") or "").strip() or uuid.uuid4().hex
    if len(job_id) > 64:
        return jsonify({"error": "Invalid job id"}), 400
    job, job_error = new_job(job_id, client_ip())
    if job_error == "duplicate":
        return jsonify({"error": "This job id is already running; use a new job id"}), 409
    if job_error == "limit":
        return jsonify({
            "error": f"You already have {MAX_JOBS_PER_CLIENT} videos in progress; "
                     "wait for one to finish before starting another."
        }), 429

    # Run the heavy download→transcribe→summarize pipeline in a background
    # thread so the browser is NOT holding a multi-minute HTTP connection.
    # Browsers and intermediaries drop long-running requests, which surfaced
    # as "Network error: Failed to fetch" on long videos. The client now
    # polls /status for progress and the final result.
    threading.Thread(target=_run_pipeline, args=(job_id, url, language),
                     daemon=True).start()
    return jsonify({"job_id": job_id, "status": "started", "phase": job["phase"]}), 202


def _run_deep_summary(job_id, session_id, language):
    """Worker thread for the on-demand detailed summary. Runs deep_summary() over
    the session's full transcript (in a pipeline slot so it never overlaps a main
    job or loads models concurrently), then stores {deep_summary} on the job for
    the client to poll via /status."""
    job = JOBS.get(job_id)
    if job is None:
        return
    slot_acquired = False
    try:
        wait_for_slot(job_id)
        slot_acquired = True
        with _sessions_lock:
            session = SESSIONS.get(session_id)
            if session is not None:
                SESSIONS.move_to_end(session_id)
        if session is None:
            job["phase"] = "error"
            job["error"] = "Session not found (expired or app restarted)"
            return

        job["phase"] = "evaluating/summarizing"
        job["current_step_start"] = time.time()
        set_job_detail(job_id, "Writing the detailed summary…")
        transcript = session.get("transcript") or ""
        text = deep_summary(transcript, language or session.get("language", "English"))
        deep_time = round(time.time() - job["current_step_start"])
        job["step_times"].append(
            {"phase": "evaluating/summarizing", "time": deep_time})

        # Persist on the session so the PDF report can include the long-form
        # summary too (the brief report lives in session["summary"]), and so the
        # time it took can be reported in the step timings.
        final_text = text.strip() or "No detailed summary was produced."
        with _sessions_lock:
            if SESSIONS.get(session_id) is session:
                session["deep_summary"] = final_text
                session["deep_time"] = deep_time

        job["phase"] = "done"
        set_job_detail(job_id, "Done")
        job["result"] = {"deep_summary": final_text, "deep_time": deep_time}
    except TimeoutError as e:
        job["phase"] = "error"
        job["error"] = str(e)
    except requests.exceptions.RequestException as e:
        job["phase"] = "error"
        job["error"] = f"Server request failed: {str(e)}"
    except Exception as e:
        job["phase"] = "error"
        job["error"] = str(e)
    finally:
        if slot_acquired:
            release_slot()
        job["finished_at"] = time.time()


@app.route("/extend", methods=["POST"])
def extend_endpoint():
    """Start an on-demand long-form "detailed summary" for an existing session.
    Async like /summarize: returns a job_id the client polls via /status. The
    transcript is already downloaded+transcribed, so this is LLM-only."""
    data = request.get_json() or {}
    session_id = (data.get("session_id") or "").strip()
    if not session_id:
        return jsonify({"error": "No session provided"}), 400

    with _sessions_lock:
        session = SESSIONS.get(session_id)
    if session is None:
        return jsonify({"error": "Session not found (expired or app restarted)"}), 404

    language = valid_language(data.get("language") or session.get("language", "English"))

    job_id = (data.get("job_id") or "").strip() or uuid.uuid4().hex
    if len(job_id) > 64:
        return jsonify({"error": "Invalid job id"}), 400
    job, job_error = new_job(job_id, client_ip())
    if job_error == "duplicate":
        return jsonify({"error": "This job id is already running; use a new job id"}), 409
    if job_error == "limit":
        return jsonify({
            "error": f"You already have {MAX_JOBS_PER_CLIENT} jobs in progress; "
                     "wait for one to finish before starting another."
        }), 429

    threading.Thread(target=_run_deep_summary, args=(job_id, session_id, language),
                     daemon=True).start()
    return jsonify({"job_id": job_id, "status": "started", "phase": job["phase"]}), 202


# ---------------------------------------------------------------------------
# Upload / stale-.part cleanup sweep.
# ---------------------------------------------------------------------------
_last_sweep = 0.0
_sweep_lock = threading.Lock()


def cleanup_stale_uploads(max_age_hours=6, part_max_age_hours=None):
    if part_max_age_hours is None:
        part_max_age_hours = PART_MAX_AGE_HOURS
    now = time.time()
    removed = 0
    for name in os.listdir(UPLOAD_FOLDER):
        path = os.path.join(UPLOAD_FOLDER, name)
        try:
            if not os.path.isfile(path):
                continue
            is_partial = name.endswith((".part", ".ytdl", ".temp")) or ".part-" in name
            max_age = part_max_age_hours if is_partial else max_age_hours
            if now - os.path.getmtime(path) > max_age * 3600:
                os.remove(path)
                removed += 1
        except OSError:
            pass
    if removed:
        print(
            f"[uploads] removed {removed} stale file(s) "
            f"(partials > {part_max_age_hours}h, others > {max_age_hours}h)",
            flush=True,
        )


def maybe_sweep_uploads():
    global _last_sweep
    now = time.time()
    with _sweep_lock:
        if now - _last_sweep < SWEEP_INTERVAL_SECONDS:
            return
        _last_sweep = now
    cleanup_stale_uploads()
    try:
        model_manager.cleanup_stale_parts(PART_MAX_AGE_HOURS)
    except Exception as e:
        print(f"[models] stale .part cleanup failed: {e}", flush=True)


@app.before_request
def sweep_uploads_before_request():
    maybe_sweep_uploads()


def main():
    """Startup: verify binaries/models (auto-download missing), then run Flask."""
    problems = verify_services()
    if problems:
        for problem in problems:
            print(f"[startup] ERROR: {problem}", file=sys.stderr, flush=True)
        print(
            "[startup] Fix the problems above (e.g. run ./start.sh which installs "
            "dependencies and auto-downloads models) and try again.",
            file=sys.stderr, flush=True,
        )
        raise SystemExit(1)
    print("[startup] binaries present, models on disk", flush=True)

    cleanup_stale_uploads()
    try:
        model_manager.cleanup_stale_parts(PART_MAX_AGE_HOURS)
    except Exception as e:
        print(f"[models] stale .part cleanup failed: {e}", flush=True)

    if PDF_REPORT_FONT == "Helvetica":
        print(
            "[startup] warning: no Unicode TTF font found; PDF export may not "
            "render Greek/non-Latin text",
            file=sys.stderr, flush=True,
        )

    def _terminate(signum, frame):
        raise SystemExit(0)

    # Ensure managed llm/whisper children are stopped on SIGTERM/SIGINT even if
    # the WSGI server is interrupted mid-request.
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _terminate)
        except (ValueError, OSError):
            pass

    server = CONFIG.get("server", {})
    try:
        app.run(
            host=server.get("host", "127.0.0.1"),
            port=int(server.get("port", 5000)),
            debug=server.get("debug", False),
            use_reloader=False,
        )
    finally:
        MANAGER.shutdown()


if __name__ == "__main__":
    main()
