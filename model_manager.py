"""
model_manager.py
================

Sequential model lifecycle manager for the YouTube Evaluator & Summarizer app,
tuned for a 16 GB Apple Silicon Mac.

Core guarantee (the whole reason this module exists):
    The Whisper speech-to-text model and the Gemma 4 E4B LLM must NEVER be
    resident in unified memory at the same time.

This module enforces that with a single memory lock and an ``_active_backend``
state machine. Whisper is always invoked as a short-lived subprocess (cli mode)
so the OS reclaims its RAM on exit; the LLM server is started on demand, kept
warm for follow-up chat, and stopped by an idle watchdog to release RAM.

The module is intentionally framework-free (no Flask) so it can be unit-tested
in isolation. Long downloads and inference are stubbable by monkey-patching the
module-level ``_run_process``, ``_http_get`` and ``_http_post`` helpers.
"""

import atexit
import os
import sys
import time
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
from urllib.parse import urlparse

import requests

# ---------------------------------------------------------------------------
# Load .env so that importing this module standalone (tests, start.sh helpers)
# still picks up configuration. If python-dotenv is unavailable we fall back to
# a tiny built-in loader.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Resource vs. data directories (mirrors app.py). When frozen (PyInstaller) the
# bundle is read-only, so shipped resources live in sys._MEIPASS while every
# write — models, uploads, logs, .pids — goes to a writable per-user data dir.
# In dev mode both are the app folder, so behaviour is unchanged.
# ---------------------------------------------------------------------------
if getattr(sys, "frozen", False):
    RESOURCE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.environ.get("YTS_DATA_DIR") or os.path.expanduser(
        os.path.join("~", "Library", "Application Support", "Yts")
    )
    _env_candidates = (os.path.join(RESOURCE_DIR, ".env"), os.path.join(DATA_DIR, ".env"))
else:
    RESOURCE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = RESOURCE_DIR
    _env_candidates = (os.path.join(DATA_DIR, ".env"),)
BASE_DIR = DATA_DIR
os.makedirs(DATA_DIR, exist_ok=True)
_DEFAULT_ENV = next((p for p in _env_candidates if os.path.exists(p)), os.path.join(DATA_DIR, ".env"))
_ENV_PATH = os.environ.get("ENV_PATH", _DEFAULT_ENV)


def _load_dotenv(path):
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(path, override=False)
        return
    except ImportError:
        pass
    # Lightweight fallback loader: never overrides an already-set variable.
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if value and value[0] in ('"', "'") and value[-1] == value[0]:
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv(_ENV_PATH)


# ---------------------------------------------------------------------------
# Configuration accessors (env-first, with sensible 16GB Mac defaults).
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


def _env_bool(key, default):
    raw = _env(key, "").strip().lower()
    if raw == "":
        return default
    return raw in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# Hardware-aware model presets.
#
# The app ships one conservative tier tuned for a 16 GB Mac, but Apple Silicon
# machines with more unified memory can run much larger models. `MODEL_PRESET`
# (default "auto") picks a sensible Whisper tier, LLM model, context size,
# thread count and summarization budget for the detected RAM — and never
# overrides a value the user has explicitly set in `.env` / the environment
# (that's the manual override). Set `MODEL_PRESET=manual` to skip detection
# entirely and use only what you provide.
#
# Tiers are chosen so that (weights + KV cache) stays well under (RAM - ~6-8 GB)
# even while a browser is open, given the app's sequential Whisper/LLM loading.
# ---------------------------------------------------------------------------
# (upper_bound_GB, whisper, llm_file, llm_url, ollama_tag, ctx, threads, s_max, s_chunk)
_MODEL_TIERS = [
    (16, "base",
     "qwen2.5-3b-instruct-q3_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q3_k_m.gguf",
     "qwen2.5:3b", 8192, 4, 12000, 8000),
    (28, "small",
     "qwen2.5-7b-instruct-q4_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf",
     "qwen2.5:7b", 32768, 6, 24000, 14000),
    (48, "small",
     "qwen2.5-14b-instruct-q4_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF/resolve/main/qwen2.5-14b-instruct-q4_k_m.gguf",
     "qwen2.5:14b", 65536, 8, 32000, 16000),
    (80, "medium",
     "qwen2.5-32b-instruct-q4_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-GGUF/resolve/main/qwen2.5-32b-instruct-q4_k_m.gguf",
     "qwen2.5:32b", 65536, 12, 40000, 20000),
    (10 ** 9, "medium",
     "qwen2.5-32b-instruct-q4_k_m.gguf",
     "https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-GGUF/resolve/main/qwen2.5-32b-instruct-q4_k_m.gguf",
     "qwen2.5:32b", 131072, 14, 48000, 24000),
]


def _detect_ram_bytes():
    """Total unified memory in bytes via `sysctl` (macOS). 0 when unavailable."""
    try:
        out = subprocess.run(
            ["sysctl", "hw.memsize"], capture_output=True, text=True, timeout=3
        )
        if out.returncode == 0:
            # macOS prints "hw.memsize: 17179869184" — take the trailing integer.
            return int(out.stdout.strip().split(":")[-1])
    except Exception:
        pass
    return 0


def _select_tier(ram_gb):
    for tier in _MODEL_TIERS:
        if ram_gb <= tier[0]:
            return tier
    return _MODEL_TIERS[-1]


def _preset_vars(ram_gb, cores, backend, local_llm, local_whisper):
    """Return the env key->value map this machine's tier wants to apply."""
    _, w, llm_file, llm_url, tag, ctx, threads, s_max, s_chunk = _select_tier(ram_gb)
    threads = max(2, min(threads, cores))
    out = {
        # Context & threads apply whether or not the models run locally.
        "LLM_CTX_SIZE": str(ctx),
        "LLM_THREADS": str(threads),
        # Larger context => larger map-reduce chunks => fewer passes on long videos.
        "SUMMARIZE_MAX_TRANSCRIPT_CHARS": str(s_max),
        "SUMMARIZE_CHUNK_CHARS": str(s_chunk),
    }
    if local_whisper:
        out["WHISPER_MODEL_PATH"] = f"./models/ggml-{w}.bin"
        out["WHISPER_MODEL_URL"] = (
            f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{w}.bin"
        )
    if local_llm:
        if backend == "llama.cpp":
            out["LLM_MODEL_PATH"] = f"./models/{llm_file}"
            out["LLM_MODEL_URL"] = llm_url
            out["LLM_MODEL"] = llm_file
        else:  # ollama: selection is a model tag, not a GGUF file
            out["LLM_MODEL"] = tag
    return out


def apply_model_preset():
    """Detect hardware and fill in unset model/env defaults for this machine.

    Runs once at import (before ModelConfig/CONFIG are built). Honours manual
    override: any key already present in the environment is left untouched.
    Returns the mode used ('auto', 'manual', or 'manual' when detection fails).
    """
    mode = _env("MODEL_PRESET", "auto").strip().lower()
    os.environ["YTS_MODEL_PRESET"] = mode if mode in ("auto", "manual") else "auto"
    if os.environ["YTS_MODEL_PRESET"] == "manual":
        return "manual"

    ram = _detect_ram_bytes()
    if ram <= 0:  # non-mac or sysctl failed -> never guess wrong; use manual
        os.environ["YTS_MODEL_TIER"] = "unknown"
        return "manual"

    ram_gb = ram // (1024 ** 3)
    cores = os.cpu_count() or 4
    backend = _env("LLM_BACKEND", "llama.cpp").strip().lower()
    local_llm = _env_bool("LOCAL_LLM", True)
    local_whisper = _env_bool("LOCAL_WHISPER", True)

    for key, value in _preset_vars(ram_gb, cores, backend, local_llm, local_whisper).items():
        if key not in os.environ:  # manual override: explicit user value wins
            os.environ[key] = value

    tier = _select_tier(ram_gb)
    os.environ["YTS_MODEL_TIER"] = f"{ram_gb}gb/{tier[1]}"
    return "auto"


apply_model_preset()


def _resolve_path(path):
    """Resolve a possibly-relative path against the project root."""
    if not path:
        return path
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(BASE_DIR, path))


# ---------------------------------------------------------------------------
# Model / process configuration snapshot.
# ---------------------------------------------------------------------------
class ModelConfig:
    def __init__(self):
        self.auto_download = _env_bool("AUTO_DOWNLOAD_MODELS", True)

        # Remote service routing. When the local flag is false, the app talks to
        # an already-running server on the remote host/port and never spawns or
        # downloads locally — the models live on the remote machine.
        self.local_whisper = _env_bool("LOCAL_WHISPER", True)
        self.local_llm = _env_bool("LOCAL_LLM", True)
        self.remote_whisper_ip = _env("REMOTE_WHISPER_IP", "127.0.0.1")
        self.remote_whisper_port = _env_int("REMOTE_WHISPER_PORT", 8090)
        self.remote_llm_ip = _env("REMOTE_LLM_IP", "127.0.0.1")
        self.remote_llm_port = _env_int("REMOTE_LLM_PORT", 8080)

        # Whisper
        self.whisper_mode = _env("WHISPER_MODE", "cli").lower()
        if not self.local_whisper:
            # A remote Whisper must be reached over HTTP; a local CLI subprocess
            # cannot talk to another machine.
            self.whisper_mode = "server"
        self.whisper_bin = _env("WHISPER_BIN", "whisper-cli")
        self.whisper_model_path = _resolve_path(_env("WHISPER_MODEL_PATH", "./models/ggml-small.bin"))
        self.whisper_model_url = _env(
            "WHISPER_MODEL_URL",
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        )
        if self.local_whisper:
            self.whisper_host = _env("WHISPER_HOST", "127.0.0.1")
            self.whisper_port = _env_int("WHISPER_PORT", 8090)
        else:
            self.whisper_host = self.remote_whisper_ip
            self.whisper_port = self.remote_whisper_port
        self.whisper_threads = _env_int("WHISPER_THREADS", 4)
        self.whisper_timeout = _env_int("WHISPER_TIMEOUT", 600)

        # LLM
        self.llm_backend = _env("LLM_BACKEND", "llama.cpp").strip().lower()
        self.llm_bin = _env("LLM_BIN", "llama-server")
        self.llm_model_path = _resolve_path(
            _env("LLM_MODEL_PATH", "./models/gemma-4-E4B-it-Q4_K_M.gguf")
        )
        self.llm_model_url = _env(
            "LLM_MODEL_URL",
            "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf",
        )
        self.llm_model = _env("LLM_MODEL", "gemma-4-E4B")
        if self.local_llm:
            self.llm_host = _env("LLM_HOST", "127.0.0.1")
            self.llm_port = _env_int("LLM_PORT", 8080)
        else:
            self.llm_host = self.remote_llm_ip
            self.llm_port = self.remote_llm_port
        self.llm_ctx_size = _env_int("LLM_CTX_SIZE", 8192)
        self.llm_gpu_layers = _env_int("LLM_GPU_LAYERS", 99)
        self.llm_threads = _env_int("LLM_THREADS", self.whisper_threads)
        self.llm_startup_timeout = _env_int("LLM_STARTUP_TIMEOUT", 60)
        self.llm_idle_timeout = _env_int("LLM_IDLE_TIMEOUT_SECONDS", 300)

        # Lifecycle bookkeeping
        self.pid_dir = _resolve_path(_env("PID_DIR", "./.pids"))
        self.part_cleanup_hours = _env_int("PART_CLEANUP_HOURS", 1)
        self.llm_models_endpoint = "/v1/models"

    @property
    def llm_base_url(self):
        return f"http://{self.llm_host}:{self.llm_port}"

    @property
    def llm_models_url(self):
        return f"{self.llm_base_url}{self.llm_models_endpoint}"

    @property
    def llm_chat_url(self):
        return f"{self.llm_base_url}/v1/chat/completions"

    @property
    def whisper_inference_url(self):
        return f"http://{self.whisper_host}:{self.whisper_port}/inference"


# ---------------------------------------------------------------------------
# Process / HTTP helpers — the seams that tests monkey-patch.
# ---------------------------------------------------------------------------
# Short-lived child processes (whisper-cli, ollama CLI calls) are tracked so a
# SIGTERM can kill them immediately. This matters because whisper-cli blocks
# inside the pipeline thread while holding the memory lock: without this the
# main thread's shutdown would wait minutes for Whisper to finish.
_ACTIVE_PROCS = set()
_ACTIVE_PROCS_LOCK = threading.Lock()


def terminate_active_processes(timeout=5):
    """Terminate every currently-running short-lived child process."""
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        try:
            if proc.poll() is None:
                proc.terminate()
        except OSError:
            pass
    deadline = time.time() + timeout
    for proc in procs:
        try:
            remaining = max(0.1, deadline - time.time())
            proc.wait(timeout=remaining)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass


def _run_process(args, capture=False, timeout=None, log_path=None):
    """Run a process to completion. Returns (returncode, stdout, stderr).

    If log_path is given, stdout/stderr are appended to that file instead of
    being captured. Live processes are registered so shutdown can cancel them.
    """
    proc = None
    log = None
    try:
        if capture:
            proc = subprocess.Popen(
                args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
        elif log_path:
            log = open(log_path, "a")
            proc = subprocess.Popen(args, stdout=log, stderr=log)
        else:
            proc = subprocess.Popen(args)

        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.add(proc)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return proc.returncode, stdout or "", stderr or ""
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
            raise
    finally:
        if proc is not None:
            with _ACTIVE_PROCS_LOCK:
                _ACTIVE_PROCS.discard(proc)
        if log is not None:
            try:
                log.close()
            except OSError:
                pass


def _start_process(args, log_path=None):
    """Start a long-running process in the background, return the Popen.

    The log is opened in write mode ("w") so that each server instance starts
    with a clean log — `logs/llm.log` then always reflects the *current* server,
    not output from earlier (possibly failed) runs. This matters for diagnosis:
    a stale error from a previous spawn should not mislead a fresh "check
    logs/llm.log" message.
    """
    if log_path:
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            log = open(log_path, "w")
        except OSError:
            log = None
        if log is not None:
            try:
                # The child inherits the descriptor; close our copy so repeated
                # idle unload/reload cycles do not leak file descriptors.
                proc = subprocess.Popen(args, stdout=log, stderr=log)
            finally:
                log.close()
            return proc
    return subprocess.Popen(args)


def _http_get(url, timeout=5, headers=None, stream=False):
    return requests.get(url, timeout=timeout, headers=headers or {}, stream=stream)


def _http_post(url, json=None, data=None, files=None, timeout=5, headers=None):
    return requests.post(url, json=json, data=data, files=files, timeout=timeout, headers=headers or {})


# ---------------------------------------------------------------------------
# Safe download (temporary .part file, atomic rename on success).
# ---------------------------------------------------------------------------
class ModelMissingError(RuntimeError):
    """Raised when a required model is missing and auto-download is disabled."""


def _is_valid_model(path):
    """A model is present only if it exists on disk AND is non-empty."""
    return (
        path
        and os.path.isfile(path)
        and os.path.getsize(path) > 0
    )


def download_file(url, dest, progress=True):
    """Stream ``url`` to ``dest`` via a ``dest.part`` temp file.

    The downloaded bytes are written to ``<dest>.part`` and only renamed to
    ``dest`` once the full download completes and the file is non-empty. This
    guarantees an interrupted download never leaves a corrupt/truncated model
    behind. Returns the final destination path.
    """
    if not url:
        raise ValueError("No download URL configured")
    dest_dir = os.path.dirname(dest)
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)

    part_path = dest + ".part"
    # Clean up any leftover .part from a previous interrupted attempt.
    if os.path.exists(part_path):
        try:
            os.remove(part_path)
        except OSError:
            pass

    print(f"[download] {url}\n           -> {dest}", flush=True)
    total_hint = None
    chunk_size = 1_048_576  # 1 MB
    downloaded = 0

    try:
        resp = _http_get(
            url, timeout=60, headers={"User-Agent": "yt-watcher/1.0"}, stream=True
        )
        try:
            resp.raise_for_status()
            try:
                total_hint = int(resp.headers.get("Content-Length", 0)) or None
            except (ValueError, AttributeError):
                total_hint = None

            with open(part_path, "wb") as out:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    out.write(chunk)
                    downloaded += len(chunk)
                    if progress and downloaded % (50 * 1024 * 1024) < chunk_size:
                        pct = ""
                        if total_hint:
                            pct = f" ({downloaded / total_hint * 100:.0f}%)"
                        print(f"[download] {downloaded / 1e6:.0f} MB{pct} ...", flush=True)
                out.flush()
                os.fsync(out)
        finally:
            try:
                resp.close()
            except Exception:
                pass

        # Never leave a corrupt/truncated model behind: an empty download is
        # rejected, and the .part is removed before raising.
        if os.path.getsize(part_path) == 0:
            _remove_quiet(part_path)
            raise RuntimeError(f"Downloaded empty file from {url}")

        # Atomic-ish rename (.part -> dest). Same-directory, so os.replace is
        # safe; fall back to copy+remove for the rare cross-device case.
        try:
            os.replace(part_path, dest)
        except OSError:
            shutil.copy(part_path, dest)
            os.remove(part_path)
    except Exception:
        # Any failure (HTTP error, interrupted stream, disk error) must NOT
        # leave a partial file behind. The destination is only ever populated
        # from a fully-written .part via the rename above.
        _remove_quiet(part_path)
        raise

    print(f"[download] done -> {dest} ({os.path.getsize(dest) / 1e6:.1f} MB)", flush=True)
    return dest


def _remove_quiet(path):
    """Remove a file if present, ignoring errors."""
    try:
        os.remove(path)
    except OSError:
        pass


def ensure_whisper_model(cfg=None):
    """Ensure the Whisper GGML model exists; download it if auto-download on."""
    cfg = cfg or ModelConfig()
    if not cfg.local_whisper:
        # Remote Whisper hosts its own model; nothing to prepare locally.
        return cfg.whisper_model_path
    path = cfg.whisper_model_path
    if _is_valid_model(path):
        return path
    if not cfg.auto_download:
        raise ModelMissingError(
            f"Whisper model not found at {path}. Set AUTO_DOWNLOAD_MODELS=true "
            f"to download it automatically, or place it manually from:\n  {cfg.whisper_model_url}"
        )
    print("[models] Whisper model missing; downloading...", flush=True)
    return download_file(cfg.whisper_model_url, path)


def _ollama_has_model(cfg):
    """Return True if the ollama daemon has ``cfg.llm_model`` present."""
    try:
        rc, out, _ = _run_process(["ollama", "list"], capture=True, timeout=20)
    except (FileNotFoundError, OSError):
        return False
    if rc != 0:
        return False
    # Tag may be "gemma4:e4b" or just the base name.
    model = cfg.llm_model
    base = model.split(":")[0]
    for line in out.splitlines():
        if model in line or base in line:
            return True
    return False


def ensure_llm_model(cfg=None):
    """Ensure the LLM model exists on disk (llama.cpp) or in ollama (ollama)."""
    cfg = cfg or ModelConfig()
    if not cfg.local_llm:
        # Remote LLM hosts its own model; nothing to prepare locally.
        return cfg.llm_model_path
    if cfg.llm_backend == "ollama":
        if _ollama_has_model(cfg):
            return cfg.llm_model
        if not cfg.auto_download:
            raise ModelMissingError(
                f"Ollama model '{cfg.llm_model}' is not installed. "
                f"Set AUTO_DOWNLOAD_MODELS=true to pull it, or run: ollama pull {cfg.llm_model}"
            )
        print(f"[models] Pulling ollama model {cfg.llm_model}...", flush=True)
        rc, out, err = _run_process(["ollama", "pull", cfg.llm_model], timeout=None)
        if rc != 0:
            raise RuntimeError(f"ollama pull failed: {err or out}")
        return cfg.llm_model

    # llama.cpp backend
    path = cfg.llm_model_path
    if _is_valid_model(path):
        return path
    if not cfg.auto_download:
        raise ModelMissingError(
            f"LLM model not found at {path}. Set AUTO_DOWNLOAD_MODELS=true to "
            f"download it automatically, or place it manually from:\n  {cfg.llm_model_url}"
        )
    print("[models] LLM model missing; downloading...", flush=True)
    return download_file(cfg.llm_model_url, path)


def ensure_all_models(cfg=None):
    """Ensure both required models are present (download if enabled)."""
    cfg = cfg or ModelConfig()
    ensure_whisper_model(cfg)
    ensure_llm_model(cfg)


def cleanup_stale_parts(max_age_hours=None, cfg=None):
    """Remove stale ``*.part`` download fragments from the model directories."""
    cfg = cfg or ModelConfig()
    if max_age_hours is None:
        max_age_hours = getattr(cfg, "part_cleanup_hours", 1)
    now = time.time()
    dirs = {
        os.path.dirname(cfg.whisper_model_path),
        os.path.dirname(cfg.llm_model_path),
    }
    dirs.discard("")
    removed = 0
    for directory in dirs:
        if not os.path.isdir(directory):
            continue
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in names:
            if not name.endswith(".part"):
                continue
            path = os.path.join(directory, name)
            try:
                if (
                    os.path.isfile(path)
                    and now - os.path.getmtime(path) > max_age_hours * 3600
                ):
                    os.remove(path)
                    removed += 1
            except OSError:
                pass
    if removed:
        print(f"[models] removed {removed} stale .part file(s)", flush=True)
    return removed


# ---------------------------------------------------------------------------
# Binary presence check (for start.sh parity & startup verification).
# ---------------------------------------------------------------------------
def _binary_available(name):
    if os.path.isabs(name):
        return os.path.isfile(name) and os.access(name, os.X_OK)
    return shutil.which(name) is not None


def required_binaries(cfg=None):
    """Return the external binaries required *on this machine*.

    A remote Whisper or LLM server runs on another machine, so its binary is
    not needed locally — only the ones we actually invoke here.
    """
    cfg = cfg or ModelConfig()
    bins = []
    if cfg.local_whisper:
        bins.append(cfg.whisper_bin)
    if cfg.local_llm:
        if cfg.llm_backend == "ollama":
            bins.append("ollama")
        else:
            bins.append(cfg.llm_bin)
    return bins


# ---------------------------------------------------------------------------
# Sequential memory manager.
# ---------------------------------------------------------------------------
class ModelManager:
    """Owns the LLM server lifecycle and the Whisper invocation.

    Enforces that the Whisper model and the LLM are never in memory together:
    every Whisper run first guarantees the LLM is stopped and no LLM request is
    in flight; every LLM use first guarantees no Whisper run is in progress.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or ModelConfig()
        self._mem_lock = threading.RLock()  # serialises backend transitions
        self._active_backend = None  # None | "whisper" | "llm"
        self._whisper_running = False
        self._whisper_proc = None
        self._shutting_down = False
        self._llm_proc = None
        self._llm_running = False
        self._llm_busy = 0  # number of active LLM requests (blocks idle unload)
        self._last_llm_use = 0.0
        self._watchdog = None
        self._watchdog_stop = threading.Event()
        self._watchdog_started = False

    # ---- invariant for tests --------------------------------------------------
    def _assert_not_both(self):
        """The central memory-budget invariant: never whisper AND llm at once."""
        if self._active_backend == "both" or (
            self._whisper_running and self._llm_running
        ) or (
            self._active_backend == "whisper" and self._llm_running
        ) or (
            self._active_backend == "llm" and self._whisper_running
        ):
            raise RuntimeError(
                "MEMORY BUDGET VIOLATION: Whisper and LLM active simultaneously"
            )

    @property
    def active_backend(self):
        return self._active_backend

    @property
    def llm_running(self):
        return self._llm_running

    @property
    def whisper_running(self):
        return self._whisper_running

    # ---- PID file helpers (so stop.sh can clean up managed children) ---------
    def _write_pid(self, name, pid):
        try:
            os.makedirs(self.cfg.pid_dir, exist_ok=True)
            with open(os.path.join(self.cfg.pid_dir, f"{name}.pid"), "w") as f:
                f.write(str(pid))
        except OSError:
            pass

    def _remove_pid(self, name):
        try:
            os.remove(os.path.join(self.cfg.pid_dir, f"{name}.pid"))
        except OSError:
            pass

    # ---- LLM server lifecycle -------------------------------------------------
    def _wait_llm_ready(self, timeout=None):
        timeout = timeout or self.cfg.llm_startup_timeout
        url = self.cfg.llm_models_url
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                resp = _http_get(url, timeout=3)
                if resp.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(0.5)
        return False

    def _llm_command(self):
        cfg = self.cfg
        if cfg.llm_backend == "ollama":
            # ollama serves itself; we never spawn it here.
            return None
        return [
            cfg.llm_bin,
            "-m", cfg.llm_model_path,
            "--host", cfg.llm_host,
            "--port", str(cfg.llm_port),
            "--ctx-size", str(cfg.llm_ctx_size),
            "--gpu-layers", str(cfg.llm_gpu_layers),
            "--threads", str(cfg.llm_threads),
            "--alias", cfg.llm_model,
        ]

    def start_llm(self, wait=True):
        """Start the LLM server (llama.cpp only) and wait for readiness."""
        cfg = self.cfg
        if self._shutting_down:
            raise RuntimeError("LLM requested while app is shutting down")
        if self._whisper_running:
            raise RuntimeError("LLM requested while Whisper is active")

        if not cfg.local_llm:
            # Remote LLM: the server is already running on another machine.
            # Never spawn or download locally — only confirm reachability.
            if wait and not self._wait_llm_ready():
                raise RuntimeError(
                    f"Remote LLM server at {cfg.llm_models_url} is not reachable. "
                    f"Start it on the remote host (e.g. llama-server --host 0.0.0.0 "
                    f"--port {cfg.llm_port}) or check REMOTE_LLM_IP/PORT."
                )
            self._llm_running = True
            self._last_llm_use = time.time()
            return True

        if cfg.llm_backend == "ollama":
            # Ensure the ollama daemon has the model loaded/available.
            ensure_llm_model(cfg)
            if wait and not self._wait_llm_ready():
                self._llm_running = False
                raise RuntimeError(
                    f"ollama is not reachable at {cfg.llm_models_url} within "
                    f"{cfg.llm_startup_timeout}s (run: ollama serve)"
                )
            self._llm_running = True
            self._last_llm_use = time.time()
            return True

        if self._llm_running:
            # The managed server may have crashed since the last request.
            if self._llm_proc is not None and self._llm_proc.poll() is not None:
                self._llm_proc = None
                self._llm_running = False
                self._remove_pid("llm")
            else:
                return True

        ensure_llm_model(cfg)  # guarantees model on disk before spawn
        cmd = self._llm_command()
        log_path = os.path.join(BASE_DIR, "logs", "llm.log")
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
        except OSError:
            pass
        proc = _start_process(cmd, log_path=log_path)
        self._llm_proc = proc
        self._llm_running = True
        self._last_llm_use = time.time()
        self._write_pid("llm", proc.pid)
        if wait:
            if not self._wait_llm_ready():
                # Server did not come up — clean up and report failure.
                self.stop_llm()
                raise RuntimeError(
                    f"LLM server failed to become ready at {cfg.llm_models_url} "
                    f"within {cfg.llm_startup_timeout}s (check logs/llm.log)"
                )
        return True

    def stop_llm(self):
        """Stop the managed LLM server and free RAM.

        For llama.cpp this SIGTERMs the managed ``llama-server`` child. For
        ollama it asks the daemon to unload the model (``ollama stop``) while
        leaving the daemon itself running.
        """
        proc = self._llm_proc
        backend = self.cfg.llm_backend
        self._llm_proc = None
        self._llm_running = False
        if self._active_backend == "llm":
            self._active_backend = None
        self._remove_pid("llm")

        if backend == "ollama":
            try:
                _run_process(["ollama", "stop", self.cfg.llm_model],
                             capture=True, timeout=20)
            except (OSError, subprocess.SubprocessError):
                pass
            return

        if proc is None:
            return
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass

    def _drain_llm(self, timeout=30):
        """Wait until no LLM request is in flight (so we can safely unload)."""
        deadline = time.time() + timeout
        while self._llm_busy > 0 and time.time() < deadline:
            time.sleep(0.2)

    def use_llm(self):
        """Acquire the LLM: start it if needed, hold the memory lock, mark busy.

        The memory lock stays held until ``release_llm()`` is called. This is
        deliberate: while an LLM request is streaming, a video pipeline cannot
        start Whisper, so the two models can never be resident together.
        """
        self._mem_lock.acquire()
        try:
            if self._whisper_running or self._active_backend == "whisper":
                raise RuntimeError("LLM requested while Whisper is active")
            self.start_llm(wait=True)
            self._active_backend = "llm"
            self._llm_busy += 1
            self._last_llm_use = time.time()
            self._assert_not_both()
            self._ensure_watchdog()
            return self.cfg
        except BaseException:
            try:
                self._mem_lock.release()
            except RuntimeError:
                pass
            raise

    def release_llm(self):
        try:
            with self._mem_lock:
                if self._llm_busy > 0:
                    self._llm_busy -= 1
                self._last_llm_use = time.time()
                if self._llm_busy == 0 and not self._llm_running:
                    self._active_backend = None
        finally:
            try:
                self._mem_lock.release()
            except RuntimeError:
                pass

    # ---- Whisper invocation ---------------------------------------------------
    def run_whisper(self, audio_path):
        """Transcribe ``audio_path`` using Whisper, guaranteeing the LLM is
        NOT resident in memory during the run (sequential memory budget).

        Returns the transcript text.
        """
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"audio file not found: {audio_path}")
        if self._shutting_down:
            raise RuntimeError("transcription requested while app is shutting down")
        cfg = self.cfg
        with self._mem_lock:
            # Phase 2 requirement: ensure the LLM is unloaded/stopped first.
            self._drain_llm()
            if self._llm_running:
                self.stop_llm()
            self._active_backend = "whisper"
            self._whisper_running = True
            self._assert_not_both()
            try:
                if cfg.whisper_mode == "server":
                    return self._run_whisper_server(audio_path)
                return self._run_whisper_cli(audio_path)
            finally:
                self._whisper_running = False
                self._active_backend = None

    def _run_whisper_cli(self, audio_path):
        cfg = self.cfg
        ensure_whisper_model(cfg)
        out_dir = tempfile.mkdtemp(prefix="whisper_", dir=UPLOAD_TMP)
        out_base = os.path.join(out_dir, "transcript")
        cmd = [
            cfg.whisper_bin,
            "-m", cfg.whisper_model_path,
            "-f", audio_path,
            "-l", "auto",
            "-t", str(cfg.whisper_threads),
            "-otxt",          # write result to a text file (NOT -ot, which is
            "-of", out_base,  # the integer --offset-t flag in whisper.cpp >=1.9)
        ]
        try:
            try:
                rc, stdout, stderr = _run_process(
                    cmd, capture=True, timeout=cfg.whisper_timeout
                )
            except subprocess.TimeoutExpired as e:
                raise RuntimeError(
                    f"whisper-cli timed out after {cfg.whisper_timeout}s"
                ) from e
            except OSError as e:
                raise RuntimeError(
                    f"could not run whisper-cli '{cfg.whisper_bin}': {e}"
                ) from e
            if self._shutting_down:
                raise RuntimeError("transcription interrupted by shutdown")
            txt_path = out_base + ".txt"
            transcript = None
            if os.path.exists(txt_path):
                with open(txt_path, encoding="utf-8", errors="replace") as f:
                    transcript = f.read()
            if not transcript:
                transcript = stdout or ""
            if rc != 0 and not transcript.strip():
                raise RuntimeError(
                    f"whisper-cli failed (rc={rc}): {(stderr or stdout)[:400]}"
                )
            print(
                f"[whisper] cli transcribe: {os.path.getsize(audio_path)/1e6:.1f} MB "
                f"({cfg.whisper_bin})",
                flush=True,
            )
            return transcript.strip()
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def _run_whisper_server(self, audio_path):
        cfg = self.cfg
        url = cfg.whisper_inference_url
        # Remote Whisper: the server already runs on another machine. POST the
        # audio directly; never spawn a local process or download a model.
        if not cfg.local_whisper:
            try:
                with open(audio_path, "rb") as f:
                    resp = _http_post(
                        url,
                        data={"language": "auto", "response_format": "text"},
                        files={"file": (os.path.basename(audio_path), f, "application/octet-stream")},
                        timeout=cfg.whisper_timeout,
                    )
                resp.raise_for_status()
                return resp.text.strip()
            except Exception as e:
                raise RuntimeError(
                    f"remote Whisper at {cfg.whisper_host}:{cfg.whisper_port} failed: {e}"
                ) from e

        ensure_whisper_model(cfg)
        cmd = [
            cfg.whisper_bin,
            "-m", cfg.whisper_model_path,
            "--host", cfg.whisper_host,
            "--port", str(cfg.whisper_port),
        ]
        # whisper-server binary name typically differs; if WHISPER_BIN points to
        # whisper-cli, server mode needs whisper-server. We trust the user's bin.
        proc = _start_process(cmd)
        self._whisper_proc = proc
        self._write_pid("whisper", proc.pid)
        url = cfg.whisper_inference_url
        ready = False
        deadline = time.time() + cfg.llm_startup_timeout
        while time.time() < deadline and proc.poll() is None:
            try:
                _http_get(f"http://{cfg.whisper_host}:{cfg.whisper_port}/", timeout=2)
                ready = True
                break
            except Exception:
                time.sleep(0.5)
        if not ready:
            self._stop_child(proc)
            self._whisper_proc = None
            self._remove_pid("whisper")
            raise RuntimeError("whisper-server did not start in time")
        try:
            with open(audio_path, "rb") as f:
                resp = _http_post(
                    url,
                    data={"language": "auto", "response_format": "text"},
                    files={"file": (os.path.basename(audio_path), f, "application/octet-stream")},
                    timeout=cfg.whisper_timeout,
                )
            resp.raise_for_status()
            return resp.text.strip()
        finally:
            self._stop_child(proc)
            self._whisper_proc = None
            self._remove_pid("whisper")

    @staticmethod
    def _stop_child(proc):
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    # ---- Idle watchdog --------------------------------------------------------
    def _ensure_watchdog(self):
        if self.cfg.llm_idle_timeout <= 0:
            return
        if (
            self._watchdog_started
            and self._watchdog is not None
            and self._watchdog.is_alive()
        ):
            return
        self._watchdog_started = True
        self._watchdog_stop.clear()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop, name="llm-idle-watchdog", daemon=True
        )
        self._watchdog.start()

    def _check_idle(self):
        """Idle-unload check. Returns True if the LLM was stopped due to idle.

        Extracted from ``_watchdog_loop`` so tests can drive it deterministically
        without waiting for the real timer to elapse.
        """
        cfg = self.cfg
        if (
            self._llm_busy == 0
            and self._llm_running
            and self._last_llm_use > 0
            and time.time() - self._last_llm_use > cfg.llm_idle_timeout
        ):
            with self._mem_lock:
                # Re-check under the lock: a request may have started meanwhile.
                if self._llm_busy == 0 and self._llm_running:
                    print(
                        f"[llm] idle for {cfg.llm_idle_timeout}s; unloading to free RAM",
                        flush=True,
                    )
                    self.stop_llm()
                    self._active_backend = None
                    return True
        return False

    def _watchdog_loop(self):
        cfg = self.cfg
        interval = max(1, min(30, cfg.llm_idle_timeout // 2 or 5))
        while not self._watchdog_stop.wait(interval):
            try:
                self._check_idle()
            except Exception as e:
                print(f"[llm] idle watchdog error: {e}", flush=True)

    # Friendly alias for tests/diagnostics.
    def _watchdog_tick(self):
        return self._check_idle()

    def shutdown(self):
        """Stop everything the manager owns (used on app shutdown).

        Shutdown must never block on a long Whisper run or a streaming LLM
        response: short-lived children are terminated up front, then the LLM is
        stopped. The memory lock is only held for the bookkeeping phase (with a
        timeout) so a wedged inference thread cannot prevent cleanup.
        """
        self._shutting_down = True
        self._watchdog_stop.set()
        thread = self._watchdog
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2)

        # Kill any whisper-cli / ollama child currently holding the pipeline.
        terminate_active_processes(timeout=5)
        whisper_proc = self._whisper_proc
        self._whisper_proc = None
        if whisper_proc is not None and whisper_proc.poll() is None:
            self._stop_child(whisper_proc)

        acquired = self._mem_lock.acquire(timeout=5)
        try:
            self.stop_llm()
            self._whisper_running = False
            self._active_backend = None
        finally:
            if acquired:
                try:
                    self._mem_lock.release()
                except RuntimeError:
                    pass


# Temporary dir for whisper-cli output files.
UPLOAD_TMP = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_TMP, exist_ok=True)

# ---------------------------------------------------------------------------
# Global singleton.
# ---------------------------------------------------------------------------
MANAGER = ModelManager()
atexit.register(MANAGER.shutdown)
