#!/usr/bin/env python3
import os
import ipaddress
import json
import re
import shutil
import socket
import tempfile
import threading
import subprocess
from typing import List, Dict, Any, Optional, Tuple
from urllib.parse import urljoin, urlparse

import torch
import numpy as np
import scipy.io.wavfile as wavfile
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from worker_auth import install_worker_auth
import vfx_engine

app = FastAPI(title="AI Cinematic Anime Engine - GitHub CPU Worker (Svara TTS & FFmpeg)")
install_worker_auth(app)

DEFAULT_TG_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
DEFAULT_TG_CHAT_ID = os.getenv("TELEGRAM_STORAGE_CHAT_ID", "")
DEFAULT_STREAM_BRIDGE = os.getenv(
    "TELEGRAM_STREAM_BRIDGE_URL", "https://api.bnai.dpdns.org/v1/media/telegram"
).rstrip("/")
TELEGRAM_MAX_UPLOAD_BYTES = int(os.getenv("TELEGRAM_MAX_UPLOAD_BYTES", str(49 * 1024 * 1024)))
MAX_DOWNLOAD_BYTES = int(os.getenv("WORKER_MAX_DOWNLOAD_BYTES", str(200 * 1024 * 1024)))

# Svara + SNAC are Apache-2.0/MIT. MMS Hindi VITS is CC-BY-NC-4.0 and is dev/test only.
SVARA_MODEL_ID = os.getenv("SVARA_MODEL_ID", "kenpath/svara-tts-v1")
SNAC_MODEL_ID = os.getenv("SNAC_MODEL_ID", "hubertsiuzdak/snac_24khz")
VITS_HINDI_MODEL_ID = os.getenv("VITS_HINDI_MODEL_ID", "facebook/mms-tts-hin")
VITS_ENGLISH_MODEL_ID = os.getenv("VITS_ENGLISH_MODEL_ID", "facebook/mms-tts-eng")
# Set SVARA_ENGINE_MODE="FULL_LLM" on 16GB+ RAM or GPU; "FAST_CPU_VITS" on 7GB GitHub Actions CPU
SVARA_ENGINE_MODE = os.getenv("SVARA_ENGINE_MODE", "AUTO")

# Commercial-safe BGM/SFX licensing. Unknown or non-commercial licenses are rejected.
AUDIO_LICENSE_ALLOWLIST = {
    "cc0",
    "cc0_1_0",
    "public_domain",
    "public_domain_1_0",
    "royalty_free",
    "royalty_free_license",
    "cc_by",
    "cc_by_4_0",
    "cc_by_sa",
    "cc_by_sa_4_0",
}
AUDIO_LICENSE_DENYLIST = {
    "cc_by_nc",
    "cc_by_nc_4_0",
    "cc_by_nc_sa",
    "cc_by_nc_sa_4_0",
    "nc",
    "noncommercial",
    "non_commercial",
}
DEFAULT_BGM_TRACK = "PIXABAY_YT_AMBIENT_01"
DEFAULT_BGM_URL = os.getenv(
    "AUDIO_DEFAULT_BGM_URL",
    "https://raw.githubusercontent.com/bnaisolution/anime-audio-assets/main/bgm/default_ambient.wav",
)
DEFAULT_BGM_LICENSE = "CC0"
AUDIO_ANTI_REPEAT_ENABLED = os.getenv("AUDIO_ANTI_REPEAT_ENABLED", "true").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
DEFAULT_AUDIO_COOLDOWN_EPISODES = int(os.getenv("AUDIO_COOLDOWN_EPISODES", "8"))
DEFAULT_AUDIO_COOLDOWN_SCENES = int(os.getenv("AUDIO_COOLDOWN_SCENES", "2"))
DEFAULT_SFX_MAX_PER_EPISODE = int(os.getenv("AUDIO_SFX_MAX_PER_EPISODE", "12"))
DEFAULT_SFX_MAX_PER_SCENE = int(os.getenv("AUDIO_SFX_MAX_PER_SCENE", "3"))
VOICE_MASTER_FILTER = (
    "highpass=f=80,"
    "acompressor=threshold=0.125:ratio=3:attack=20:release=250,"
    "loudnorm=I=-18:TP=-2:LRA=11,"
    "aresample=48000"
)
MAX_SCENE_EXTENSION_SEC = float(os.getenv("MAX_SCENE_EXTENSION_SEC", "60"))

TTS_LOCK = threading.Lock()
TTS_CACHE: Dict[str, Any] = {}

# Voice acoustic profiles matching WF-01 & WF-03 catalog (Rule 39)
VOICE_ACOUSTIC_MAP = {
    "svara_hi_male_hero_01": {
        "speaker_tag": "hindi_male",
        "gender": "male",
        "base_pitch": 0.96,
        "base_rate": 1.02,
        "eq_filter": "equalizer=f=140:width_type=h:width=100:g=3,equalizer=f=3200:width_type=h:width=1000:g=2",
    },
    "svara_hi_female_lead_01": {
        "speaker_tag": "hindi_female",
        "gender": "female",
        "base_pitch": 1.22,
        "base_rate": 1.04,
        "eq_filter": "equalizer=f=240:width_type=h:width=100:g=2,equalizer=f=4500:width_type=h:width=1200:g=3",
    },
    "svara_hi_narrator_epic_01": {
        "speaker_tag": "hindi_male",
        "gender": "male",
        "base_pitch": 0.88,
        "base_rate": 0.96,
        "eq_filter": "equalizer=f=110:width_type=h:width=80:g=5,equalizer=f=2800:width_type=h:width=800:g=2",
    },
    "supertonic_hi_male_deep_02": {
        "speaker_tag": "hindi_male",
        "gender": "male",
        "base_pitch": 0.84,
        "base_rate": 0.95,
        "eq_filter": "equalizer=f=95:width_type=h:width=70:g=6,equalizer=f=2400:width_type=h:width=800:g=2",
    },
    "supertonic_hi_female_calm_02": {
        "speaker_tag": "hindi_female",
        "gender": "female",
        "base_pitch": 1.16,
        "base_rate": 0.97,
        "eq_filter": "equalizer=f=220:width_type=h:width=100:g=2,equalizer=f=3800:width_type=h:width=1000:g=2",
    },
}

EMOTION_TAG_MAP = {
    "neutral": "neutral",
    "anger": "angry",
    "joy": "happy",
    "sadness": "sad",
    "fear": "fearful",
}


# ==============================================================================
# PYDANTIC SCHEMAS (MATCHING storywf03.json)
# ==============================================================================
class TelegramUploadConfig(BaseModel):
    enabled: bool = True
    bot_token: Optional[str] = None
    chat_id: Optional[str] = None
    stream_bridge_url: Optional[str] = None


class TtsSynthesisRequest(BaseModel):
    project_id: str
    episode_no: int
    scene_order: int
    provider: str = "Svara TTS"
    language: str = "hi"
    voice_text: str
    voice_id: str = "svara_hi_male_hero_01"
    emotion: str = "neutral"
    pitch_multiplier: float = 1.0
    rate_multiplier: float = 1.0
    telegram_upload: Optional[TelegramUploadConfig] = None


class SfxTrackItem(BaseModel):
    sfx_code: str = "DEFAULT_SILENCE_00"
    audio_url: Optional[str] = None
    fallback_tier: Optional[str] = None
    license: Optional[str] = None
    attribution_required: bool = False


class AudioCandidate(BaseModel):
    id: Optional[str] = None
    track_name: Optional[str] = None
    sfx_name: Optional[str] = None
    genre: Optional[str] = None
    mood: Optional[str] = None
    category: Optional[str] = None
    file_url: Optional[str] = None
    license: Optional[str] = None
    attribution_required: bool = False
    usage_count: int = 0


class AudioUsageRow(BaseModel):
    audio_type: Optional[str] = None
    resolved_url: Optional[str] = None
    resolved_code: Optional[str] = None
    episode_no: Optional[int] = None
    created_at: Optional[str] = None


class AudioSelectionConfig(BaseModel):
    bgm_candidates: List[AudioCandidate] = []
    sfx_candidates: List[AudioCandidate] = []
    recent_usage: List[AudioUsageRow] = []
    cooldown_episodes: int = DEFAULT_AUDIO_COOLDOWN_EPISODES
    cooldown_scenes: int = DEFAULT_AUDIO_COOLDOWN_SCENES
    license_allowlist: List[str] = []
    sfx_max_per_episode: int = DEFAULT_SFX_MAX_PER_EPISODE
    sfx_max_per_scene: int = DEFAULT_SFX_MAX_PER_SCENE


class SceneManifestItem(BaseModel):
    scene_order: int
    parent_scene_order: Optional[int] = None
    shot_id: Optional[str] = None
    shot_order: Optional[int] = None
    shot_type: Optional[str] = None
    camera_idx: Optional[int] = None
    shot_manifest: List[Dict[str, Any]] = []
    transition_in: Optional[str] = None
    transition_out: Optional[str] = None
    first_frame_url: Optional[str] = None
    last_frame_url: Optional[str] = None
    duration_sec: float = 5.0
    routing_type: str = "STATIC"
    camera_motion_type: str = "KEN_BURNS"
    emotion: Optional[str] = None
    visual_medium: Optional[str] = None
    camera_json: Optional[Dict[str, Any]] = None
    continuity_json: Optional[Dict[str, Any]] = None
    scene_state_json: Optional[Dict[str, Any]] = None
    keyframe_url: Optional[str] = None
    video_input_url: Optional[str] = None
    image_input_url: Optional[str] = None
    voice_audio_url: Optional[str] = None
    video_input_telegram_file_id: Optional[str] = None
    image_input_telegram_file_id: Optional[str] = None
    voice_audio_telegram_file_id: Optional[str] = None
    has_dialogue: bool = False
    subtitle_text: str = ""
    bgm_hint: Optional[Dict[str, Any]] = None
    sfx_hint: List[str] = []
    bgm_track_url: Optional[str] = None
    bgm_tier: Optional[str] = None
    sfx_tracks: List[SfxTrackItem] = []


class FfmpegEpisodeRequest(BaseModel):
    project_id: str
    episode_no: int
    engine: str = "GITHUB_CPU_FFMPEG"
    target_duration_sec: Optional[float] = None
    shot_level_assembly: bool = False
    ducking_db: float = -8.0
    crossfade_ms: int = 500
    target_loudness_lufs: float = -16.0
    burn_subtitles: bool = True
    filter_complex: Optional[str] = None
    raw_ffmpeg_command: Optional[str] = None
    scenes_manifest: List[SceneManifestItem]
    audio_selection: Optional[AudioSelectionConfig] = None
    telegram_upload: Optional[TelegramUploadConfig] = None


# ==============================================================================
# HELPERS: TELEGRAM UPLOAD & ASSET DOWNLOADER
# ==============================================================================
def upload_to_telegram(
    file_path: str, caption: str, tg_cfg: Optional[TelegramUploadConfig]
) -> Dict[str, Optional[str]]:
    bot_token = (tg_cfg.bot_token if tg_cfg and tg_cfg.bot_token else DEFAULT_TG_BOT_TOKEN).strip()
    chat_id = (tg_cfg.chat_id if tg_cfg and tg_cfg.chat_id else DEFAULT_TG_CHAT_ID).strip()
    bridge_base = (
        tg_cfg.stream_bridge_url if tg_cfg and tg_cfg.stream_bridge_url else DEFAULT_STREAM_BRIDGE
    ).rstrip("/")

    if not bot_token or not chat_id or not os.path.exists(file_path):
        return {"file_id": None, "telegram_url": None}

    url = f"https://api.telegram.org/bot{bot_token}/sendDocument"
    for attempt in range(3):
        try:
            with open(file_path, "rb") as f:
                res = requests.post(
                    url,
                    data={"chat_id": chat_id, "caption": caption[:1024]},
                    files={"document": f},
                    timeout=180,
                )
            if res.ok:
                result = res.json().get("result", {})
                media_obj = (
                    result.get("document")
                    or result.get("video")
                    or result.get("audio")
                    or result.get("voice")
                    or {}
                )
                file_id = media_obj.get("file_id")
                if file_id:
                    stream_url = f"{bridge_base}/{file_id}" if bridge_base else None
                    return {"file_id": file_id, "telegram_url": stream_url}
        except Exception as exc:
            print(f"[TELEGRAM UPLOAD RETRY {attempt + 1}/3] {exc}")
    return {"file_id": None, "telegram_url": None}


def deliver_output(
    file_path: str,
    caption: str,
    tg_cfg: Optional[TelegramUploadConfig],
) -> Dict[str, Optional[str]]:
    """Uploads generated output and fails loudly when storage is expected but unavailable."""
    if not os.path.exists(file_path) or os.path.getsize(file_path) <= 0:
        raise HTTPException(status_code=500, detail="Generated output file is missing or empty.")
    if os.path.getsize(file_path) > TELEGRAM_MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Generated output exceeds Telegram document limit ({TELEGRAM_MAX_UPLOAD_BYTES} bytes).",
        )
    result = upload_to_telegram(file_path, caption, tg_cfg)
    explicitly_disabled = tg_cfg is not None and getattr(tg_cfg, "enabled", True) is False
    if explicitly_disabled:
        return result
    if not result.get("file_id"):
        raise HTTPException(
            status_code=502,
            detail="Telegram storage upload failed or is not configured. Check bot token and chat id.",
        )
    return result


def _safe_remote_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        if parsed.username or parsed.password:
            return False
        host = parsed.hostname.strip().lower()
        if host in {"localhost", "metadata", "metadata.google.internal"}:
            return False
        infos = socket.getaddrinfo(host, None)
        if not infos:
            return False
        for info in infos:
            address = info[4][0].split("%", 1)[0]
            ip = ipaddress.ip_address(address)
            if not ip.is_global:
                return False
        return True
    except Exception:
        return False


def download_telegram_file(
    file_id: str, dest_path: str, tg_cfg: Optional[TelegramUploadConfig]
) -> bool:
    bot_token = (tg_cfg.bot_token if tg_cfg and tg_cfg.bot_token else DEFAULT_TG_BOT_TOKEN).strip()
    if not bot_token or not file_id:
        return False
    try:
        meta = requests.get(
            f"https://api.telegram.org/bot{bot_token}/getFile",
            params={"file_id": file_id},
            timeout=30,
        )
        if not meta.ok:
            return False
        tg_path = (meta.json().get("result") or {}).get("file_path")
        if not tg_path:
            return False
        with requests.get(
            f"https://api.telegram.org/file/bot{bot_token}/{tg_path}",
            stream=True,
            timeout=120,
        ) as resp:
            if not resp.ok:
                return False
            with open(dest_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    f.write(chunk)
        return os.path.exists(dest_path) and os.path.getsize(dest_path) > 0
    except Exception as exc:
        print(f"[DOWNLOAD WARN] Telegram file download failed: {type(exc).__name__}")
        return False


def download_file(
    url: str, dest_path: str, tg_cfg: Optional[TelegramUploadConfig] = None
) -> bool:
    if not url:
        return False
    if url.startswith("tg://"):
        return download_telegram_file(url[5:], dest_path, tg_cfg)
    try:
        headers = {"Bypass-Tunnel-Reminder": "true", "User-Agent": "AnimeEngineCPUWorker/1.0"}
        current = url
        for _ in range(4):
            if not _safe_remote_url(current):
                print("[DOWNLOAD WARN] Rejected non-public URL")
                return False
            with requests.get(
                current, headers=headers, stream=True, timeout=60, allow_redirects=False
            ) as r:
                if getattr(r, "is_redirect", False):
                    location = getattr(r, "headers", {}).get("location")
                    if not location:
                        return False
                    current = urljoin(current, location)
                    continue
                if not r.ok:
                    return False
                declared = int(getattr(r, "headers", {}).get("Content-Length") or 0)
                if declared > MAX_DOWNLOAD_BYTES:
                    return False
                written = 0
                with open(dest_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        written += len(chunk)
                        if written > MAX_DOWNLOAD_BYTES:
                            raise ValueError("download exceeds size limit")
                        f.write(chunk)
                return os.path.exists(dest_path) and os.path.getsize(dest_path) > 0
        return False
    except Exception as exc:
        print(f"[DOWNLOAD WARN] Failed remote asset: {type(exc).__name__}")
        return False


def probe_duration(file_path: str, default_sec: float = 5.0) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                file_path,
            ],
            text=True,
            timeout=15,
        ).strip()
        val = float(out)
        return val if val > 0.2 else default_sec
    except Exception:
        return default_sec


def probe_av_durations(file_path: str) -> Dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,duration",
                "-of",
                "json",
                file_path,
            ],
            text=True,
            timeout=30,
        )
        streams = json.loads(out or "{}").get("streams") or []
        video = 0.0
        audio = 0.0
        for stream in streams:
            try:
                duration = float(stream.get("duration") or 0)
            except (TypeError, ValueError):
                duration = 0.0
            if stream.get("codec_type") == "video":
                video = max(video, duration)
            elif stream.get("codec_type") == "audio":
                audio = max(audio, duration)
        return {"video_sec": video, "audio_sec": audio}
    except Exception:
        return {"video_sec": 0.0, "audio_sec": 0.0}


# ==============================================================================
# OPEN-SOURCE SVARA-TTS (kenpath/svara-tts-v1) & VITS LOADER
# ==============================================================================
def load_svara_llm_engine():
    if "svara_llm" in TTS_CACHE:
        return TTS_CACHE["svara_llm"]

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from snac import SNAC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.bfloat16

    print(f"[SVARA-TTS] Loading {SVARA_MODEL_ID} & SNAC 24kHz on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(SVARA_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        SVARA_MODEL_ID,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    snac_model = SNAC.from_pretrained(SNAC_MODEL_ID).eval().to(device)
    TTS_CACHE["svara_llm"] = (tokenizer, model, snac_model, device)
    return TTS_CACHE["svara_llm"]


def load_fast_vits_engine(language: str = "hi"):
    normalized_language = "en" if str(language).lower().startswith("en") else "hi"
    cache_key = "english_vits" if normalized_language == "en" else "hindi_vits"
    if cache_key in TTS_CACHE:
        return TTS_CACHE[cache_key]

    from transformers import VitsModel, AutoTokenizer

    model_id = VITS_ENGLISH_MODEL_ID if normalized_language == "en" else VITS_HINDI_MODEL_ID
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SVARA-VITS] Loading dev/test VITS fallback {model_id} ({normalized_language}) on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = VitsModel.from_pretrained(model_id).to(device)
    model.eval()
    TTS_CACHE[cache_key] = (tokenizer, model, device)
    return TTS_CACHE[cache_key]


def decode_svara_snac_tokens(generated_ids: List[int], snac_model: Any, device: str) -> Optional[np.ndarray]:
    """Decodes Svara-TTS SNAC 7-token audio frames into 24kHz PCM float waveform."""
    AUDIO_CODE_BASE_OFFSET = 128266
    audio_tokens = [t - AUDIO_CODE_BASE_OFFSET for t in generated_ids if t >= AUDIO_CODE_BASE_OFFSET]
    num_frames = len(audio_tokens) // 7
    if num_frames == 0:
        return None

    audio_tokens = audio_tokens[: num_frames * 7]
    codes_0, codes_1, codes_2 = [], [], []

    for i in range(num_frames):
        base = i * 7
        codes_0.append(audio_tokens[base] % 4096)
        codes_1.extend([
            (audio_tokens[base + 1] - 4096) % 4096,
            (audio_tokens[base + 4] - (4 * 4096)) % 4096,
        ])
        codes_2.extend([
            (audio_tokens[base + 2] - (2 * 4096)) % 4096,
            (audio_tokens[base + 3] - (3 * 4096)) % 4096,
            (audio_tokens[base + 5] - (5 * 4096)) % 4096,
            (audio_tokens[base + 6] - (6 * 4096)) % 4096,
        ])

    codes = [
        torch.tensor(codes_0, dtype=torch.long, device=device).unsqueeze(0),
        torch.tensor(codes_1, dtype=torch.long, device=device).unsqueeze(0),
        torch.tensor(codes_2, dtype=torch.long, device=device).unsqueeze(0),
    ]
    with torch.inference_mode():
        audio_hat = snac_model.decode(codes)
    return audio_hat.squeeze().cpu().numpy()


def roman_hinglish_to_devanagari_fallback(text: str) -> str:
    """Ensures Roman Hinglish words also pronounce cleanly on Devanagari VITS models."""
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate
        # If text has no Devanagari characters, transliterate Roman Hinglish -> Devanagari
        if not any("\u0900" <= ch <= "\u097f" for ch in text):
            return transliterate(text.lower(), sanscript.ITRANS, sanscript.DEVANAGARI)
    except Exception:
        pass
    return text


def synthesize_open_source_speech(
    text: str,
    voice_id: str,
    emotion: str,
    raw_wav_path: str,
    language: str = "hi",
) -> str:
    """Runs Svara-TTS v1 (or fast VITS on low-RAM CPU runners) with zero Microsoft/Edge code."""
    profile = VOICE_ACOUSTIC_MAP.get(voice_id, VOICE_ACOUSTIC_MAP["svara_hi_male_hero_01"])
    emotion_tag = EMOTION_TAG_MAP.get(emotion.lower(), "neutral")
    normalized_language = "en" if str(language).lower().startswith("en") else "hi"
    use_full_svara = normalized_language == "hi" and (
        SVARA_ENGINE_MODE.upper() == "FULL_LLM"
        or (SVARA_ENGINE_MODE.upper() == "AUTO" and torch.cuda.is_available())
    )

    with TTS_LOCK:
        if use_full_svara:
            try:
                tokenizer, model, snac_model, device = load_svara_llm_engine()
                prompt = f"{profile['speaker_tag']} ({emotion_tag}): {text.strip()}"
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                with torch.inference_mode():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=1200,
                        do_sample=True,
                        temperature=0.65,
                        top_p=0.9,
                        repetition_penalty=1.1,
                    )
                gen_tokens = output_ids[0][inputs["input_ids"].shape[1] :].tolist()
                waveform = decode_svara_snac_tokens(gen_tokens, snac_model, device)
                if waveform is not None and len(waveform) > 100:
                    pcm16 = np.int16(np.clip(waveform, -1.0, 1.0) * 32767)
                    wavfile.write(raw_wav_path, 24000, pcm16)
                    return raw_wav_path
            except Exception as e:
                print(f"[SVARA LLM FALLBACK TO VITS] {e}")

        # Commercial-Safe Open-Source VITS Synthesis (Runs in <0.8s on GitHub Actions CPU)
        tokenizer, model, device = load_fast_vits_engine(normalized_language)
        norm_text = roman_hinglish_to_devanagari_fallback(text.strip()) if normalized_language == "hi" else text.strip()
        inputs = tokenizer(norm_text, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model(**inputs).waveform
        waveform = output.squeeze().cpu().numpy()
        sr = int(model.config.sampling_rate)
        pcm16 = np.int16(np.clip(waveform, -1.0, 1.0) * 32767)
        wavfile.write(raw_wav_path, sr, pcm16)
        return raw_wav_path


def run_tts_pipeline(req: TtsSynthesisRequest) -> Dict[str, Any]:
    if not req.voice_text or not req.voice_text.strip():
        raise HTTPException(status_code=400, detail="voice_text cannot be empty")

    profile = VOICE_ACOUSTIC_MAP.get(req.voice_id, VOICE_ACOUSTIC_MAP["svara_hi_male_hero_01"])

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_wav = os.path.join(tmpdir, "raw_open_source.wav")
        final_wav = os.path.join(
            tmpdir, f"proj_{req.project_id[:8]}_ep{req.episode_no}_sc{req.scene_order}_voice.wav"
        )

        synthesize_open_source_speech(req.voice_text, req.voice_id, req.emotion, raw_wav, req.language)

        # Combine character base pitch/rate with scene emotion multipliers from storywf03
        total_pitch = max(
            0.70, min(1.45, float(profile["base_pitch"]) * float(req.pitch_multiplier or 1.0))
        )
        total_rate = max(
            0.75, min(1.50, float(profile["base_rate"]) * float(req.rate_multiplier or 1.0))
        )
        effective_tempo = max(0.5, min(2.0, total_rate / total_pitch))

        in_sr = 16000
        try:
            in_sr, _ = wavfile.read(raw_wav)
        except Exception:
            in_sr = 16000

        af_chain = (
            f"asetrate={in_sr}*{total_pitch:.3f},aresample=44100,atempo={effective_tempo:.3f},"
            f"{profile['eq_filter']},loudnorm=I=-16:TP=-1.5:LRA=11"
        )

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                raw_wav,
                "-af",
                af_chain,
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                final_wav,
            ],
            check=True,
            timeout=60,
        )

        file_size = os.path.getsize(final_wav)
        duration_sec = probe_duration(final_wav, 4.0)

        caption = (
            f"🎙️ [{req.provider}] Project: {req.project_id} | Ep: {req.episode_no} | "
            f"Scene: {req.scene_order} | Voice: {req.voice_id} ({req.emotion}) | Language: {req.language}"
        )
        tg_res = deliver_output(final_wav, caption, req.telegram_upload)
        normalized_language = "en" if str(req.language).lower().startswith("en") else "hi"
        full_svara = normalized_language == "hi" and (
            SVARA_ENGINE_MODE.upper() == "FULL_LLM"
            or (SVARA_ENGINE_MODE.upper() == "AUTO" and torch.cuda.is_available())
        )
        license_label = (
            "Apache-2.0 (Svara-TTS/SNAC)"
            if full_svara
            else (
                "CC-BY-NC-4.0 (MMS English VITS; DEV/TEST ONLY)"
                if normalized_language == "en"
                else "CC-BY-NC-4.0 (MMS Hindi VITS; DEV/TEST ONLY)"
            )
        )

        return {
            "ok": True,
            "provider": req.provider,
            "license": license_label,
            "language": normalized_language,
            "voice_id": req.voice_id,
            "duration_sec": round(duration_sec, 2),
            "file_size_bytes": file_size,
            "telegram_file_id": tg_res["file_id"],
            "tg_file_id": tg_res["file_id"],
            "telegram_url": tg_res["telegram_url"],
            "audio_url": tg_res["telegram_url"],
        }


# ==============================================================================
# ENDPOINT 1A & 1B: /v1/tts/svara (Primary) & /v1/tts/supertonic (Fallback)
# ==============================================================================
@app.post("/v1/tts/svara")
def synthesize_svara_endpoint(req: TtsSynthesisRequest):
    if SVARA_ENGINE_MODE.upper() != "FULL_LLM":
        raise HTTPException(
            status_code=422,
            detail="TTS_LICENSE_UNSUPPORTED: CPU MMS fallback is disabled; GPU Svara (FULL_LLM) is required.",
        )
    return run_tts_pipeline(req)


@app.post("/v1/tts/supertonic")
def synthesize_supertonic_endpoint(req: TtsSynthesisRequest):
    if SVARA_ENGINE_MODE.upper() != "FULL_LLM":
        raise HTTPException(
            status_code=422,
            detail="TTS_LICENSE_UNSUPPORTED: CPU Supertonic fallback is disabled; GPU Svara (FULL_LLM) is required.",
        )
    return run_tts_pipeline(req)


# ==============================================================================
# SUBTITLE (.ASS) & SCENE CAMERA MOTION BUILDERS
# ==============================================================================
def format_ass_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int(round((seconds - int(seconds)) * 100))
    if centis >= 100:
        centis = 99
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"


def generate_ass_subtitle_file(
    subtitle_events: List[Dict[str, Any]], ass_path: str
) -> str:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans Devanagari,30,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2.5,1.0,2,40,40,36,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header.strip()]
    for ev in subtitle_events:
        text = (ev.get("text") or "").replace("\n", "\\N").strip()
        if not text:
            continue
        start_str = format_ass_time(ev["start"])
        end_str = format_ass_time(ev["end"])
        lines.append(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{text}")

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return ass_path



def measure_audio_stats(path: str) -> Dict[str, Any]:
    """Measures real audio loudness/clipping with ffmpeg (volumedetect)."""
    stats: Dict[str, Any] = {
        "mean_volume_db": None,
        "max_volume_db": None,
        "clipping_detected": None,
        "measured": False,
    }
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", path, "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        mean_match = re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB", proc.stderr)
        max_match = re.search(r"max_volume:\s*(-?[\d.]+)\s*dB", proc.stderr)
        if mean_match:
            stats["mean_volume_db"] = float(mean_match.group(1))
        if max_match:
            stats["max_volume_db"] = float(max_match.group(1))
            stats["clipping_detected"] = float(max_match.group(1)) >= -0.1
        stats["measured"] = bool(mean_match and max_match)

        try:
            loudness_proc = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-i",
                    path,
                    "-af",
                    "ebur128=peak=true",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                timeout=180,
            )
            integrated_matches = re.findall(
                r"I:\s*(-?[\d.]+)\s*LUFS", loudness_proc.stderr
            )
            peak_match = re.search(
                r"Peak:\s*(-?[\d.]+)\s*dBFS", loudness_proc.stderr
            )
            if integrated_matches:
                stats["integrated_lufs"] = float(integrated_matches[-1])
            if peak_match:
                stats["true_peak_db"] = float(peak_match.group(1))
        except Exception as exc:
            print(f"[WARN] ebur128 measurement failed: {exc}")

        try:
            probe_proc = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=sample_rate,channels",
                    "-of",
                    "json",
                    path,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            streams = (json.loads(probe_proc.stdout or "{}").get("streams") or [])
            if streams:
                stream = streams[0]
                if stream.get("sample_rate"):
                    stats["sample_rate_hz"] = int(stream["sample_rate"])
                if stream.get("channels"):
                    stats["channels"] = int(stream["channels"])
        except Exception as exc:
            print(f"[WARN] audio stream probe failed: {exc}")
    except Exception as exc:  # measurement must never fail the render
        print(f"[WARN] audio measurement failed: {exc}")
    return stats


def fit_voice_to_scene(voice_dur: float, planned_dur: float) -> Tuple[float, str]:
    """Extend the visual timeline to fit the voice; compress only beyond the hard cap."""
    planned = max(1.0, float(planned_dur or 5.0))
    voice = max(0.1, float(voice_dur or 0.1))
    if voice <= max(0.5, planned - 0.05):
        return planned, f"apad=whole_dur={planned:.2f}"
    max_extended = min(MAX_SCENE_EXTENSION_SEC, max(planned * 2.5, planned + 12.0))
    if voice + 0.15 <= max_extended:
        fitted = max(planned, voice + 0.15)
        return fitted, f"apad=whole_dur={fitted:.2f}"
    tempo = min(2.0, max(1.0, voice / max(0.5, max_extended - 0.10)))
    return (
        max_extended,
        f"atempo={tempo:.3f},atrim=0:{max_extended:.2f},apad=whole_dur={max_extended:.2f}",
    )


def _normalize_audio_token(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def _is_commercial_license_allowed(value: Any, allowlist: Optional[List[str]] = None) -> bool:
    normalized = _normalize_audio_token(value)
    if not normalized:
        return False
    if (
        normalized in AUDIO_LICENSE_DENYLIST
        or "noncommercial" in normalized
        or normalized.endswith("_nc")
        or "_nc_" in normalized
    ):
        return False
    allowed = {
        _normalize_audio_token(item)
        for item in (allowlist or [])
        if _normalize_audio_token(item)
    }
    if allowed:
        return normalized in allowed
    return normalized in AUDIO_LICENSE_ALLOWLIST


def _candidate_score(
    candidate: AudioCandidate,
    recent_episode_by_url: Dict[str, int],
    current_episode: int,
    cooldown_episodes: int,
) -> Tuple[int, int, str, str]:
    url = (candidate.file_url or "").strip()
    last_episode = int(recent_episode_by_url.get(url, -10**9))
    in_cooldown = 1 if last_episode >= 0 and (current_episode - last_episode) <= max(1, cooldown_episodes) else 0
    usage_count = max(0, int(getattr(candidate, "usage_count", 0) or 0))
    label = getattr(candidate, "track_name", None) or getattr(candidate, "sfx_name", None) or ""
    return (in_cooldown, usage_count, label, url)


def _select_bgm_candidate(
    scene: SceneManifestItem,
    candidates: List[AudioCandidate],
    recent_episode_by_url: Dict[str, int],
    previous_url: Optional[str],
    allowlist: Optional[List[str]],
    cooldown_episodes: int,
    current_episode: int,
) -> Tuple[AudioCandidate, str, str]:
    requested_category = _normalize_audio_token((scene.bgm_hint or {}).get("category") or "cinematic_anime")
    requested_mood = _normalize_audio_token((scene.bgm_hint or {}).get("mood") or "neutral")

    eligible = [
        candidate
        for candidate in candidates
        if (candidate.file_url or "").strip()
        and _is_commercial_license_allowed(candidate.license, allowlist)
    ]
    exact = [
        candidate
        for candidate in eligible
        if _normalize_audio_token(candidate.genre) == requested_category
        and _normalize_audio_token(candidate.mood) == requested_mood
    ]
    category = [
        candidate
        for candidate in eligible
        if _normalize_audio_token(candidate.genre) == requested_category
    ]
    pool = exact or category or eligible
    if previous_url:
        without_previous = [candidate for candidate in pool if (candidate.file_url or "").strip() != previous_url]
        if without_previous:
            pool = without_previous

    if not pool:
        fallback = AudioCandidate(
            track_name=DEFAULT_BGM_TRACK,
            genre=requested_category,
            mood=requested_mood,
            file_url=DEFAULT_BGM_URL,
            license=DEFAULT_BGM_LICENSE,
            usage_count=0,
        )
        return fallback, "TIER_3_DEFAULT_CC0", "no_eligible_licensed_candidate"

    scored = sorted(
        pool,
        key=lambda candidate: _candidate_score(
            candidate, recent_episode_by_url, current_episode, cooldown_episodes
        ),
    )
    selected = scored[0]
    if exact:
        tier = "TIER_1_EXACT_CATEGORY_MOOD"
    elif category:
        tier = "TIER_2_CATEGORY_ONLY"
    else:
        tier = "TIER_3_LICENSE_SAFE"
    reason = "cooldown_exhausted_least_recent" if all(
        _candidate_score(candidate, recent_episode_by_url, current_episode, cooldown_episodes)[0]
        for candidate in pool
    ) else "licensed_candidate_selected"
    return selected, tier, reason


def _select_sfx_candidate(
    query: str,
    candidates: List[AudioCandidate],
    recent_episode_by_url: Dict[str, int],
    used_urls: set,
    allowlist: Optional[List[str]],
    cooldown_episodes: int,
    current_episode: int,
) -> Tuple[Optional[AudioCandidate], str, str]:
    normalized_query = _normalize_audio_token(query)
    if not normalized_query:
        default_sfx = next(
            (c for c in candidates if c.sfx_name == "DEFAULT_SILENCE_00"),
            None
        )
        if default_sfx:
            return default_sfx, "TIER_3_SILENCE_FALLBACK", "using_default_silence"
        return None, "TIER_3_SILENCE_FALLBACK", "empty_sfx_hint"

    eligible = [
        candidate
        for candidate in candidates
        if (candidate.file_url or "").strip()
        and _is_commercial_license_allowed(candidate.license, allowlist)
        and (candidate.file_url or "").strip() not in used_urls
    ]
    exact = [
        candidate
        for candidate in eligible
        if _normalize_audio_token(candidate.sfx_name) == normalized_query
    ]
    category = []
    for candidate in eligible:
        normalized_category = _normalize_audio_token(candidate.category)
        if normalized_category and (
            normalized_category == normalized_query
            or normalized_query in normalized_category
            or normalized_category in normalized_query
        ):
            category.append(candidate)
    query_tokens = [
        token
        for token in re.split(r"[^a-z0-9]+", query.lower())
        if len(token) >= 3
    ]
    token_match = []
    if query_tokens:
        for candidate in eligible:
            name = _normalize_audio_token(candidate.sfx_name)
            cat = _normalize_audio_token(candidate.category)
            if any(token in name or token in cat or name in token or cat in token for token in query_tokens):
                token_match.append(candidate)
    pool = exact or category or token_match
    if not pool:
        return None, "TIER_3_SILENCE_FALLBACK", "no_eligible_licensed_candidate"

    scored = sorted(
        pool,
        key=lambda candidate: _candidate_score(
            candidate, recent_episode_by_url, current_episode, cooldown_episodes
        ),
    )
    selected = scored[0]
    tier = "TIER_1_EXACT_SFX" if exact else ("TIER_2_TYPE_FALLBACK" if category else "TIER_2_TOKEN_FALLBACK")
    reason = "cooldown_exhausted_least_recent" if all(
        _candidate_score(candidate, recent_episode_by_url, current_episode, cooldown_episodes)[0]
        for candidate in pool
    ) else "licensed_candidate_selected"
    return selected, tier, reason


def _audio_log_row(
    req: FfmpegEpisodeRequest,
    scene: SceneManifestItem,
    audio_type: str,
    candidate: Optional[AudioCandidate],
    tier: str,
    reason: str,
    requested_hint: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "project_id": req.project_id,
        "episode_no": req.episode_no,
        "scene_order": scene.scene_order,
        "audio_type": audio_type,
        "audio_id": getattr(candidate, "id", None) if candidate else None,
        "resolved_code": (
            (getattr(candidate, "track_name", None) or getattr(candidate, "sfx_name", None))
            if candidate
            else ("DEFAULT_SILENCE_00" if audio_type == "SFX" else DEFAULT_BGM_TRACK)
        ),
        "resolved_url": (getattr(candidate, "file_url", None) if candidate else None),
        "license": (getattr(candidate, "license", None) if candidate else None),
        "attribution_required": bool(getattr(candidate, "attribution_required", False)) if candidate else False,
        "fallback_tier": tier,
        "selection_reason": reason,
        "requested_hint": requested_hint,
        "usage_count": int(getattr(candidate, "usage_count", 0) or 0) if candidate else 0,
        "engine": "GITHUB_CPU_FFMPEG",
    }


def select_audio_for_scenes(
    req: FfmpegEpisodeRequest, sorted_scenes: List[SceneManifestItem]
) -> List[Dict[str, Any]]:
    """Authoritative CPU-side BGM/SFX selection with license and cooldown checks."""
    config = getattr(req, "audio_selection", None)
    if not config:
        return []
    if not AUDIO_ANTI_REPEAT_ENABLED:
        return []

    allowlist = config.license_allowlist or []
    recent_bgm: Dict[str, int] = {}
    recent_sfx: Dict[str, int] = {}
    for row in config.recent_usage or []:
        url = (row.resolved_url or "").strip()
        if not url:
            continue
        audio_type = (row.audio_type or "").upper()
        target = recent_bgm if audio_type == "BGM" else recent_sfx if audio_type == "SFX" else None
        if target is None:
            continue
        episode_no = int(row.episode_no or 0)
        target[url] = max(target.get(url, -10**9), episode_no)

    current_episode = int(req.episode_no or 0)
    cooldown_episodes = max(1, int(config.cooldown_episodes or DEFAULT_AUDIO_COOLDOWN_EPISODES))
    max_sfx_per_episode = max(0, int(config.sfx_max_per_episode or DEFAULT_SFX_MAX_PER_EPISODE))
    max_sfx_per_scene = max(0, int(config.sfx_max_per_scene or DEFAULT_SFX_MAX_PER_SCENE))

    logs: List[Dict[str, Any]] = []
    previous_bgm_url: Optional[str] = None
    sfx_used = 0

    for scene in sorted_scenes:
        selected_bgm, bgm_tier, bgm_reason = _select_bgm_candidate(
            scene,
            config.bgm_candidates,
            recent_bgm,
            previous_bgm_url,
            allowlist,
            cooldown_episodes,
            current_episode,
        )
        scene.bgm_track_url = selected_bgm.file_url
        scene.bgm_tier = bgm_tier
        previous_bgm_url = selected_bgm.file_url
        logs.append(
            _audio_log_row(
                req,
                scene,
                "BGM",
                selected_bgm,
                bgm_tier,
                bgm_reason,
                {
                    "category": _normalize_audio_token((scene.bgm_hint or {}).get("category") or "cinematic_anime"),
                    "mood": _normalize_audio_token((scene.bgm_hint or {}).get("mood") or "neutral"),
                },
            )
        )

        selected_sfx: List[SfxTrackItem] = []
        used_scene_urls = set()
        for raw_hint in list(scene.sfx_hint or [])[:max_sfx_per_scene]:
            if sfx_used >= max_sfx_per_episode:
                break
            selected, sfx_tier, sfx_reason = _select_sfx_candidate(
                str(raw_hint),
                config.sfx_candidates,
                recent_sfx,
                used_scene_urls,
                allowlist,
                cooldown_episodes,
                current_episode,
            )
            logs.append(
                _audio_log_row(
                    req,
                    scene,
                    "SFX",
                    selected,
                    sfx_tier,
                    sfx_reason,
                    {"sfx": _normalize_audio_token(raw_hint)},
                )
            )
            if selected is None:
                continue
            used_scene_urls.add((selected.file_url or "").strip())
            selected_sfx.append(
                SfxTrackItem(
                    sfx_code=selected.sfx_name or "DEFAULT_SILENCE_00",
                    audio_url=selected.file_url,
                    fallback_tier=sfx_tier,
                    license=selected.license,
                    attribution_required=bool(selected.attribution_required),
                )
            )
            sfx_used += 1
        scene.sfx_tracks = selected_sfx

    return logs


def summarize_audio_selection(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    bgm_logs = [row for row in logs if row.get("audio_type") == "BGM"]
    sfx_logs = [row for row in logs if row.get("audio_type") == "SFX"]
    sfx_selected = [row for row in sfx_logs if row.get("resolved_url")]
    bgm_tiers: Dict[str, int] = {}
    sfx_tiers: Dict[str, int] = {}
    for row in bgm_logs:
        tier = str(row.get("fallback_tier") or "UNKNOWN")
        bgm_tiers[tier] = bgm_tiers.get(tier, 0) + 1
    for row in sfx_logs:
        tier = str(row.get("fallback_tier") or "UNKNOWN")
        sfx_tiers[tier] = sfx_tiers.get(tier, 0) + 1
    return {
        "bgm_selected": len([row for row in bgm_logs if row.get("resolved_url")]),
        "sfx_selected": len(sfx_selected),
        "sfx_silence": len(sfx_logs) - len(sfx_selected),
        "bgm_licenses": sorted({str(row.get("license") or "UNKNOWN") for row in bgm_logs}),
        "sfx_licenses": sorted({str(row.get("license") or "UNKNOWN") for row in sfx_logs if row.get("resolved_url")}),
        "bgm_tiers": bgm_tiers,
        "sfx_tiers": sfx_tiers,
        "commercial_license_ok": all(
            _is_commercial_license_allowed(row.get("license"))
            for row in logs
            if row.get("resolved_url")
        ),
    }


def build_bgm_timeline(
    sorted_scenes: List[SceneManifestItem],
    rendered_segments: List[Dict[str, Any]],
    tmpdir: str,
    output_path: str,
    tg_cfg: Optional[TelegramUploadConfig] = None,
) -> None:
    """Build a per-scene BGM bed, preserving scene-level music changes."""
    segment_paths: List[str] = []
    cache: Dict[str, str] = {}
    for idx, sc in enumerate(sorted_scenes):
        duration = max(0.5, float(rendered_segments[idx].get("duration_sec") or sc.duration_sec or 5.0))
        seg_path = os.path.join(tmpdir, f"bgm_seg_{idx:03d}.wav")
        url = (sc.bgm_track_url or "").strip()
        raw_path = cache.get(url)
        if url and not raw_path:
            raw_path = os.path.join(tmpdir, f"bgm_src_{len(cache):03d}.bin")
            if download_file(url, raw_path, tg_cfg):
                cache[url] = raw_path
            else:
                raw_path = None
        if url and raw_path:
            fade = min(0.35, duration / 4.0)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-stream_loop", "-1", "-i", raw_path,
                    "-t", f"{duration:.2f}",
                    "-af", f"atrim=0:{duration:.2f},afade=t=in:st=0:d={fade:.2f},afade=t=out:st={max(0.0, duration - fade):.2f}:d={fade:.2f}",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", seg_path,
                ],
                check=True,
                timeout=120,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                    "-t", f"{duration:.2f}", "-c:a", "pcm_s16le", seg_path,
                ],
                check=True,
                timeout=60,
            )
        segment_paths.append(seg_path)

    concat_list = os.path.join(tmpdir, "bgm_concat.txt")
    with open(concat_list, "w", encoding="utf-8") as handle:
        for path in segment_paths:
            handle.write(f"file '{path}'\n")
    if not segment_paths:
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                "-t", "1.0", "-c:a", "pcm_s16le", output_path,
            ],
            check=True,
            timeout=60,
        )
        return
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list, "-c:a", "pcm_s16le", output_path],
        check=True,
        timeout=180,
    )


def _with_vfx_scene_filter(scene: Any, base_vf: str, total_frames: int) -> str:
    try:
        extra = vfx_engine.build_scene_filter(
            scene,
            total_frames=total_frames,
            base_filter=base_vf,
        )
    except Exception:
        extra = ""
    if not extra:
        return base_vf
    suffix = ",format=yuv420p"
    if base_vf.endswith(suffix):
        return base_vf[: -len(suffix)] + "," + extra + suffix
    return f"{base_vf},{extra}" if base_vf else extra


def _idx_tag(idx: Any) -> str:
    return f"{idx:03d}" if isinstance(idx, int) else str(idx)


def _clone_scene(sc: SceneManifestItem) -> SceneManifestItem:
    try:
        return sc.model_copy(deep=True)
    except AttributeError:
        return sc.copy(deep=True)


def render_single_scene_segment(
    sc: SceneManifestItem,
    tmpdir: str,
    idx: Any,
    tg_cfg: Optional[TelegramUploadConfig] = None,
    audio_only: bool = False,
    planned_duration: Optional[float] = None,
) -> Dict[str, Any]:
    tag = _idx_tag(idx)
    seg_video_out = os.path.join(tmpdir, f"seg_video_{tag}.mp4")
    seg_voice_out = os.path.join(tmpdir, f"seg_voice_{tag}.wav")

    raw_voice = os.path.join(tmpdir, f"raw_voice_{tag}.wav")
    has_voice_file = False
    voice_source = (
        f"tg://{sc.voice_audio_telegram_file_id}"
        if sc.voice_audio_telegram_file_id
        else sc.voice_audio_url
    )
    if voice_source:
        has_voice_file = download_file(voice_source, raw_voice, tg_cfg)

    scene_dur = float(planned_duration or sc.duration_sec or 5.0)
    if has_voice_file:
        voice_dur = probe_duration(raw_voice, scene_dur)
        scene_dur, voice_filter = fit_voice_to_scene(voice_dur, scene_dur)
        voice_filter = f"{voice_filter},{VOICE_MASTER_FILTER}"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                raw_voice,
                "-af",
                voice_filter,
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                seg_voice_out,
            ],
            check=True,
            timeout=90,
        )
    else:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
                "-t",
                f"{scene_dur:.2f}",
                "-c:a",
                "pcm_s16le",
                seg_voice_out,
            ],
            check=True,
            timeout=60,
        )

    seg_sfx_out = os.path.join(tmpdir, f"seg_sfx_{tag}.wav")
    downloaded_sfx = []
    for s_idx, sfx_item in enumerate(sc.sfx_tracks or []):
        if sfx_item.audio_url:
            sfx_path = os.path.join(tmpdir, f"sfx_{tag}_{s_idx}.mp3")
            if download_file(sfx_item.audio_url, sfx_path):
                downloaded_sfx.append(sfx_path)

    if downloaded_sfx:
        sfx_cmd = ["ffmpeg", "-y"]
        sfx_filters = []
        sfx_labels = []
        for s_idx, sfx_path in enumerate(downloaded_sfx):
            sfx_cmd += ["-i", sfx_path]
            label = f"sfx{s_idx}"
            sfx_filters.append(f"[{s_idx}:a]volume=0.55,aresample=48000,apad[{label}]")
            sfx_labels.append(f"[{label}]")
        if len(sfx_labels) == 1:
            sfx_filters.append(f"{sfx_labels[0]}atrim=0:{scene_dur:.2f},asetpts=N/SR/TB[sfx_out]")
        else:
            sfx_filters.append(
                f"{''.join(sfx_labels)}amix=inputs={len(sfx_labels)}:duration=longest:dropout_transition=0.5:normalize=0,"
                f"atrim=0:{scene_dur:.2f},asetpts=N/SR/TB[sfx_out]"
            )
        sfx_cmd += [
            "-filter_complex",
            ";".join(sfx_filters),
            "-map",
            "[sfx_out]",
            "-t",
            f"{scene_dur:.2f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            seg_sfx_out,
        ]
        subprocess.run(sfx_cmd, check=True, timeout=120)
    else:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
                "-t",
                f"{scene_dur:.2f}",
                "-c:a",
                "pcm_s16le",
                seg_sfx_out,
            ],
            check=True,
            timeout=60,
        )

    if audio_only:
        return {
            "video_path": None,
            "voice_path": seg_voice_out,
            "sfx_path": seg_sfx_out,
            "duration_sec": scene_dur,
            "subtitle_text": sc.subtitle_text,
            "scene_order": sc.scene_order,
            "parent_scene_order": sc.parent_scene_order,
            "shot_id": sc.shot_id,
            "shot_order": sc.shot_order,
            "shot_type": sc.shot_type,
            "camera_idx": sc.camera_idx,
            "transition_in": sc.transition_in,
            "transition_out": sc.transition_out,
            "first_frame_url": sc.first_frame_url,
            "last_frame_url": sc.last_frame_url,
            "camera_json": sc.camera_json,
            "continuity_json": sc.continuity_json,
            "scene_state_json": sc.scene_state_json,
            "keyframe_url": sc.keyframe_url,
            "shots": [],
            "shots_rendered": 0,
        }

    visual_source = (
        f"tg://{sc.video_input_telegram_file_id}"
        if sc.video_input_telegram_file_id
        else (
            f"tg://{sc.image_input_telegram_file_id}"
            if sc.image_input_telegram_file_id
            else (sc.video_input_url or sc.image_input_url)
        )
    )
    raw_visual = os.path.join(tmpdir, f"raw_visual_{tag}")
    has_visual = download_file(visual_source or "", raw_visual, tg_cfg)

    total_frames = max(24, int(round(scene_dur * 24)))
    cam_type = (sc.camera_motion_type or "KEN_BURNS").upper()

    if has_visual:
        is_video_stream = False
        try:
            probe_out = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_type,codec_name,avg_frame_rate,duration,nb_frames",
                    "-of",
                    "json",
                    raw_visual,
                ],
                text=True,
                timeout=15,
            )
            streams = json.loads(probe_out).get("streams", [])
            if streams:
                stream = streams[0]
                codec = str(stream.get("codec_name") or "").lower()
                image_codecs = {"png", "mjpeg", "bmp", "gif", "webp", "tiff"}
                frame_rate = str(stream.get("avg_frame_rate") or "0/0")
                try:
                    numerator, denominator = frame_rate.split("/", 1)
                    fps = float(numerator) / float(denominator) if float(denominator) else 0.0
                except Exception:
                    fps = 0.0
                try:
                    duration = float(stream.get("duration") or 0)
                except Exception:
                    duration = 0.0
                try:
                    frames = int(stream.get("nb_frames") or 0)
                except Exception:
                    frames = 0
                if (
                    stream.get("codec_type") == "video"
                    and codec not in image_codecs
                    and (frames > 1 or duration > 0.1 or fps > 0.0)
                ):
                    is_video_stream = True
        except Exception:
            is_video_stream = False

        if is_video_stream:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-stream_loop",
                    "-1",
                    "-i",
                    raw_visual,
                    "-t",
                    f"{scene_dur:.2f}",
                    "-vf",
                    _with_vfx_scene_filter(
                        sc,
                        "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=24,format=yuv420p",
                        total_frames,
                    ),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    seg_video_out,
                ],
                check=True,
                timeout=180,
            )
        else:
            camera_filter = ""
            try:
                camera_filter = vfx_engine.build_camera_json_zoompan(
                    sc, total_frames=total_frames
                )
            except Exception:
                camera_filter = ""
            if camera_filter:
                vf = (
                    f"scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440,"
                    f"{camera_filter},format=yuv420p"
                )
            elif cam_type in ("KEN_BURNS", "ZOOM"):
                vf = (
                    f"scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440,"
                    f"zoompan=z='min(zoom+0.0012,1.25)':"
                    f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                    f"d={total_frames}:s=1280x720:fps=24,format=yuv420p"
                )
            elif cam_type == "PAN":
                vf = (
                    f"scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440,"
                    f"zoompan=z=1.15:"
                    f"x='(iw-iw/zoom)*(on/{total_frames})':y='ih/2-(ih/zoom/2)':"
                    f"d={total_frames}:s=1280x720:fps=24,format=yuv420p"
                )
            else:
                vf = "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=24,format=yuv420p"

            vf = _with_vfx_scene_filter(sc, vf, total_frames)

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loop",
                    "1",
                    "-i",
                    raw_visual,
                    "-t",
                    f"{scene_dur:.2f}",
                    "-vf",
                    vf,
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    seg_video_out,
                ],
                check=True,
                timeout=180,
            )
    else:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=#101420:s=1280x720:r=24:d={scene_dur:.2f}",
                "-vf",
                _with_vfx_scene_filter(sc, "format=yuv420p", total_frames),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                seg_video_out,
            ],
            check=True,
            timeout=60,
        )

    return {
        "video_path": seg_video_out,
        "voice_path": seg_voice_out,
        "sfx_path": seg_sfx_out,
        "duration_sec": scene_dur,
        "subtitle_text": sc.subtitle_text,
        "scene_order": sc.scene_order,
        "parent_scene_order": sc.parent_scene_order,
        "shot_id": sc.shot_id,
        "shot_order": sc.shot_order,
        "shot_type": sc.shot_type,
        "camera_idx": sc.camera_idx,
        "transition_in": sc.transition_in,
        "transition_out": sc.transition_out,
        "first_frame_url": sc.first_frame_url,
        "last_frame_url": sc.last_frame_url,
        "camera_json": sc.camera_json,
        "continuity_json": sc.continuity_json,
        "scene_state_json": sc.scene_state_json,
        "keyframe_url": sc.keyframe_url,
        "shots": [],
        "shots_rendered": 1,
    }


def render_scene_with_shots(
    sc: SceneManifestItem,
    tmpdir: str,
    idx: Any,
    tg_cfg: Optional[TelegramUploadConfig] = None,
) -> Dict[str, Any]:
    shots = [
        shot for shot in (sc.shot_manifest or []) if isinstance(shot, dict)
    ]
    shots.sort(key=lambda shot: int(shot.get("shot_order") or 0))
    if not shots:
        return render_single_scene_segment(sc, tmpdir, idx, tg_cfg)

    planned = 0.0
    for shot in shots:
        try:
            planned += max(0.1, float(shot.get("duration_sec") or shot.get("duration") or 0))
        except (TypeError, ValueError):
            continue
    if planned <= 0:
        planned = float(sc.duration_sec or 5.0)

    audio_seg = render_single_scene_segment(
        sc,
        tmpdir,
        f"{_idx_tag(idx)}_audio",
        tg_cfg,
        audio_only=True,
        planned_duration=planned,
    )
    scene_dur = float(audio_seg["duration_sec"])
    scale = scene_dur / planned if planned > 0 else 1.0

    shot_list = os.path.join(tmpdir, f"shot_list_{_idx_tag(idx)}.txt")
    shot_meta: List[Dict[str, Any]] = []
    shot_videos: List[str] = []
    with open(shot_list, "w") as handle:
        for shot_index, shot in enumerate(shots):
            try:
                base_dur = max(
                    0.5,
                    float(
                        shot.get("duration_sec")
                        or shot.get("duration")
                        or planned / max(1, len(shots))
                    ),
                )
            except (TypeError, ValueError):
                base_dur = planned / max(1, len(shots))
            shot_dur = round(base_dur * scale, 3)
            shot_scene = _clone_scene(sc)
            shot_scene.parent_scene_order = sc.scene_order
            shot_scene.shot_id = shot.get("shot_id")
            shot_scene.shot_order = shot.get("shot_order")
            shot_scene.shot_type = shot.get("shot_type")
            shot_scene.camera_idx = shot.get("camera_idx")
            shot_scene.duration_sec = shot_dur
            shot_camera = shot.get("camera_json")
            shot_scene.camera_json = shot_camera or sc.camera_json
            if isinstance(shot_camera, dict) and shot_camera.get("movement"):
                shot_scene.camera_motion_type = str(shot_camera.get("movement"))
            shot_scene.first_frame_url = shot.get("first_frame_url") or sc.first_frame_url
            shot_scene.last_frame_url = shot.get("last_frame_url") or sc.last_frame_url
            shot_scene.transition_in = (
                shot.get("transition_in") or (sc.transition_in if shot_index == 0 else None)
            )
            shot_scene.transition_out = (
                shot.get("transition_out")
                or (sc.transition_out if shot_index == len(shots) - 1 else None)
            )
            shot_scene.voice_audio_url = None
            shot_scene.voice_audio_telegram_file_id = None
            shot_scene.has_dialogue = False
            shot_scene.subtitle_text = ""
            shot_scene.sfx_tracks = []
            shot_scene.sfx_hint = []
            shot_scene.bgm_track_url = None
            shot_seg = render_single_scene_segment(
                shot_scene,
                tmpdir,
                f"{_idx_tag(idx)}_s{shot_index:02d}",
                tg_cfg,
            )
            shot_videos.append(shot_seg["video_path"])
            handle.write(f"file '{shot_seg['video_path']}'\n")
            shot_meta.append(
                {
                    "shot_id": shot_scene.shot_id,
                    "shot_order": shot_scene.shot_order,
                    "shot_type": shot_scene.shot_type,
                    "camera_idx": shot_scene.camera_idx,
                    "duration_sec": shot_scene.duration_sec,
                    "camera_json": shot_scene.camera_json,
                    "first_frame_url": shot_scene.first_frame_url,
                    "last_frame_url": shot_scene.last_frame_url,
                    "transition_in": shot_scene.transition_in,
                    "transition_out": shot_scene.transition_out,
                }
            )

    scene_video = os.path.join(tmpdir, f"seg_video_{_idx_tag(idx)}.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            shot_list,
            "-c",
            "copy",
            scene_video,
        ],
        check=True,
        timeout=300,
    )
    return {
        "video_path": scene_video,
        "voice_path": audio_seg["voice_path"],
        "sfx_path": audio_seg["sfx_path"],
        "duration_sec": round(sum(item["duration_sec"] for item in shot_meta), 3),
        "subtitle_text": sc.subtitle_text,
        "scene_order": sc.scene_order,
        "parent_scene_order": sc.parent_scene_order,
        "shot_id": sc.shot_id,
        "shot_order": sc.shot_order,
        "shot_type": sc.shot_type,
        "camera_idx": sc.camera_idx,
        "transition_in": sc.transition_in,
        "transition_out": sc.transition_out,
        "first_frame_url": sc.first_frame_url,
        "last_frame_url": sc.last_frame_url,
        "camera_json": sc.camera_json,
        "continuity_json": sc.continuity_json,
        "scene_state_json": sc.scene_state_json,
        "keyframe_url": sc.keyframe_url,
        "shots": shot_meta,
        "shots_rendered": len(shot_meta),
    }


# ==============================================================================
# ENDPOINT 2: /v1/ffmpeg/render-episode (Branch F Master Episode Assembler)
# ==============================================================================
@app.post("/v1/ffmpeg/render-episode")
def render_episode(req: FfmpegEpisodeRequest):
    if not req.scenes_manifest:
        raise HTTPException(status_code=400, detail="scenes_manifest cannot be empty")

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            sorted_scenes = sorted(
                req.scenes_manifest,
                key=lambda x: (x.scene_order, x.shot_order if x.shot_order is not None else 0),
            )
            audio_selection_log = select_audio_for_scenes(req, sorted_scenes)
            audio_selection_summary = summarize_audio_selection(audio_selection_log)
            rendered_segments = []
            subtitle_events = []
            cursor_sec = 0.0

            use_shot_level = bool(req.shot_level_assembly)
            for idx, sc in enumerate(sorted_scenes):
                if use_shot_level and sc.shot_manifest:
                    seg = render_scene_with_shots(sc, tmpdir, idx, req.telegram_upload)
                else:
                    seg = render_single_scene_segment(sc, tmpdir, idx, req.telegram_upload)
                rendered_segments.append(seg)
                dur = seg["duration_sec"]
                if seg["subtitle_text"]:
                    subtitle_events.append(
                        {
                            "start": cursor_sec + 0.1,
                            "end": cursor_sec + max(0.5, dur - 0.1),
                            "text": seg["subtitle_text"],
                        }
                    )
                cursor_sec += dur

            total_ep_duration = max(1.0, cursor_sec)
            shots_rendered = sum(
                int(seg.get("shots_rendered", 1) or 1) for seg in rendered_segments
            )
            target_duration = float(req.target_duration_sec or 0)
            duration_delta = total_ep_duration - target_duration if target_duration > 0 else 0.0
            duration_tolerance = max(5.0, target_duration * 0.02) if target_duration > 0 else 0.0
            duration_status = "UNSPECIFIED"
            if target_duration > 0:
                duration_status = "PASS" if abs(duration_delta) <= duration_tolerance else "OUT_OF_TOLERANCE"

            vid_list_txt = os.path.join(tmpdir, "vid_list.txt")
            voice_list_txt = os.path.join(tmpdir, "voice_list.txt")
            sfx_list_txt = os.path.join(tmpdir, "sfx_list.txt")

            with open(vid_list_txt, "w") as fv, open(voice_list_txt, "w") as fa, open(
                sfx_list_txt, "w"
            ) as fs:
                for seg in rendered_segments:
                    fv.write(f"file '{seg['video_path']}'\n")
                    fa.write(f"file '{seg['voice_path']}'\n")
                    fs.write(f"file '{seg['sfx_path']}'\n")

            concat_vid = os.path.join(tmpdir, "concat_video.mp4")
            concat_voice = os.path.join(tmpdir, "concat_voice.wav")
            concat_sfx = os.path.join(tmpdir, "concat_sfx.wav")

            vfx_plan = vfx_engine.build_video_plan(
                [
                    {
                        "path": seg["video_path"],
                        "duration_sec": seg["duration_sec"],
                        "scene": sc,
                    }
                    for seg, sc in zip(rendered_segments, sorted_scenes)
                ]
            )
            if vfx_plan["mode"] == "xfade":
                vfx_vid = os.path.join(tmpdir, "vfx_video.mp4")
                vfx_inputs: List[str] = []
                for seg in rendered_segments:
                    vfx_inputs.extend(["-i", seg["video_path"]])
                subprocess.run(
                    ["ffmpeg", "-y"]
                    + vfx_inputs
                    + [
                        "-filter_complex",
                        vfx_plan["filter_complex"],
                        "-map",
                        vfx_plan["output_label"],
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "20",
                        "-pix_fmt",
                        "yuv420p",
                        vfx_vid,
                    ],
                    check=True,
                    timeout=600,
                )
                video_for_final = vfx_vid
            else:
                subprocess.run(
                    ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", vid_list_txt, "-c", "copy", concat_vid],
                    check=True,
                    timeout=120,
                )
                video_for_final = concat_vid
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", voice_list_txt, "-c", "copy", concat_voice],
                check=True,
                timeout=120,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", sfx_list_txt, "-c", "copy", concat_sfx],
                check=True,
                timeout=120,
            )

            bgm_wav = os.path.join(tmpdir, "bgm_master.wav")
            build_bgm_timeline(sorted_scenes, rendered_segments, tmpdir, bgm_wav, req.telegram_upload)

            ass_path = os.path.join(tmpdir, "episode_subtitles.ass")
            has_subs = req.burn_subtitles and len(subtitle_events) > 0
            if has_subs:
                generate_ass_subtitle_file(subtitle_events, ass_path)

            final_mp4 = os.path.join(
                tmpdir, f"proj_{req.project_id[:8]}_ep_{req.episode_no}_master.mp4"
            )

            bgm_gain_db = float(req.ducking_db if req.ducking_db is not None else -8.0)
            target_loudness_lufs = float(
                req.target_loudness_lufs if req.target_loudness_lufs is not None else -16.0
            )
            audio_filter = (
                f"[2:a]volume={bgm_gain_db}dB[bgm_low];"
                "[bgm_low][1:a]sidechaincompress=threshold=0.025:ratio=4:attack=40:release=400:level_sc=1[bgm_ducked];"
                "[1:a][bgm_ducked][3:a]amix=inputs=3:duration=first:dropout_transition=0.5:normalize=0[a_mixed];"
                f"[a_mixed]loudnorm=I={target_loudness_lufs}:TP=-1.5:LRA=11,"
                "alimiter=limit=0.8414:attack=5:release=50:level=false,aresample=48000[audio_master]"
            )

            if has_subs:
                escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")
                full_filter = f"{audio_filter};[0:v]subtitles='{escaped_ass}'[video_final]"
                video_map = "[video_final]"
            else:
                full_filter = audio_filter
                video_map = "0:v"

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    video_for_final,
                    "-i",
                    concat_voice,
                    "-i",
                    bgm_wav,
                    "-i",
                    concat_sfx,
                    "-filter_complex",
                    full_filter,
                    "-map",
                    video_map,
                    "-map",
                    "[audio_master]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "20",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    final_mp4,
                ],
                check=True,
                timeout=600,
            )

            actual_duration = probe_duration(final_mp4, total_ep_duration)
            av_probe = probe_av_durations(final_mp4)
            av_drift = abs(
                float(av_probe.get("video_sec") or actual_duration)
                - float(av_probe.get("audio_sec") or actual_duration)
            )
            if target_duration > 0:
                duration_delta = actual_duration - target_duration
                duration_status = (
                    "PASS"
                    if abs(duration_delta) <= duration_tolerance
                    else "OUT_OF_TOLERANCE"
                )
            file_size = os.path.getsize(final_mp4)
            caption = (
                f"🎬 [MASTER EPISODE] Project: {req.project_id} | Episode: {req.episode_no} | "
                f"Scenes: {len(sorted_scenes)} | Duration: {round(actual_duration, 1)}s"
            )
            tg_res = deliver_output(final_mp4, caption, req.telegram_upload)
            audio_stats = measure_audio_stats(final_mp4)

            return {
                "ok": True,
                "engine": req.engine,
                "episode_no": req.episode_no,
                "duration_sec": round(actual_duration, 3),
                "planned_duration_sec": round(total_ep_duration, 3),
                "actual_duration_sec": round(actual_duration, 3),
                "av_drift_sec": round(av_drift, 3),
                "target_duration_sec": round(target_duration, 2) if target_duration > 0 else None,
                "duration_delta_sec": round(duration_delta, 2) if target_duration > 0 else None,
                "duration_status": duration_status,
                "audio_stats": audio_stats,
                "audio_master_lufs": target_loudness_lufs,
                "audio_selection_log": audio_selection_log,
                "audio_selection_summary": audio_selection_summary,
                "vfx": {
                    "enabled": bool(vfx_plan.get("enabled")),
                    "mode": vfx_plan.get("mode"),
                    "preset_mode": vfx_plan.get("preset_mode"),
                    "transition_count": vfx_plan.get("transition_count", 0),
                    "transitions": vfx_plan.get("transitions", []),
                },
                "file_size_bytes": file_size,
                "telegram_file_id": tg_res["file_id"],
                "tg_file_id": tg_res["file_id"],
                "telegram_url": tg_res["telegram_url"],
                "final_video_url": tg_res["telegram_url"],
                "output_url": tg_res["telegram_url"],
                "shots_rendered": shots_rendered,
                "artifact_manifest": [
                    {
                        "scene_order": seg.get("scene_order"),
                        "shots": seg.get("shots", []),
                        "parent_scene_order": seg.get("parent_scene_order"),
                        "shot_id": seg.get("shot_id"),
                        "shot_order": seg.get("shot_order"),
                        "shot_type": seg.get("shot_type"),
                        "camera_idx": seg.get("camera_idx"),
                        "transition_in": seg.get("transition_in"),
                        "transition_out": seg.get("transition_out"),
                        "first_frame_url": seg.get("first_frame_url"),
                        "last_frame_url": seg.get("last_frame_url"),
                        "duration_sec": seg.get("duration_sec"),
                        "keyframe_url": seg.get("keyframe_url"),
                        "camera_json": seg.get("camera_json"),
                        "continuity_json": seg.get("continuity_json"),
                        "scene_state_json": seg.get("scene_state_json"),
                    }
                    for seg in rendered_segments
                ],
            }
    except subprocess.CalledProcessError as cpe:
        raise HTTPException(status_code=500, detail=f"FFmpeg execution error: {cpe}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Episode rendering failed: {exc}")


@app.get("/health")
def health():
    return {
        "ok": True,
        "worker": "github-cpu-worker",
        "tts_engine": "Svara-TTS v1 (Apache-2.0) + MMS Hindi VITS (CC-BY-NC-4.0 dev/test)",
        "license_mode": "DEV_TEST" if SVARA_ENGINE_MODE.upper() != "FULL_LLM" else "COMMERCIAL_REVIEW_REQUIRED",
        "vfx": vfx_engine.summary(),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
