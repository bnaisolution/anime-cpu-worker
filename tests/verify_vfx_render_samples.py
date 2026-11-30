#!/usr/bin/env python3
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

WORKER_DIR = Path(__file__).resolve().parents[1]
TOOLS_DIR = WORKER_DIR / ".tools" / "ffmpeg"
MAIN_PATH = WORKER_DIR / "main.py"
VFX_PATH = WORKER_DIR / "vfx_engine.py"
REPORT_PATH = WORKER_DIR / "docs" / "evidence" / "vfx_stage4_report.json"

MEDIUMS = [
    "ANIME", "MANHWA", "3D", "2D_ANIMATION",
    "REAL_HUMAN", "LIVE_ACTION", "CINEMATIC", "HYBRID",
]
EMOTIONS = {
    "ANIME": "happy",
    "MANHWA": "sad",
    "3D": "anger",
    "2D_ANIMATION": "happy",
    "REAL_HUMAN": "neutral",
    "LIVE_ACTION": "fear",
    "CINEMATIC": "surprise",
    "HYBRID": "neutral",
}

os.environ["PATH"] = f"{TOOLS_DIR}:{os.environ.get('PATH', '')}"
for key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_STORAGE_CHAT_ID", "AUDIO_DEFAULT_BGM_URL"):
    os.environ.pop(key, None)
os.environ["AUDIO_ANTI_REPEAT_ENABLED"] = "false"
os.environ["VFX_PRESET_MODE"] = "safe"
os.environ["VFX_MAX_TRANSITIONS"] = "4"
os.environ["VFX_TRANSITION_SEC"] = "0.4"

sys.path.insert(0, str(WORKER_DIR))
if "torch" not in sys.modules:
    sys.modules["torch"] = types.ModuleType("torch")
if "numpy" not in sys.modules:
    np_stub = types.ModuleType("numpy")
    np_stub.ndarray = object
    np_stub.float32 = "float32"
    np_stub.int16 = "int16"
    sys.modules["numpy"] = np_stub
if "scipy" not in sys.modules:
    scipy_stub = types.ModuleType("scipy")
    scipy_io_stub = types.ModuleType("scipy.io")
    wavfile_stub = types.ModuleType("scipy.io.wavfile")
    wavfile_stub.read = lambda *a, **k: (0, None)
    wavfile_stub.write = lambda *a, **k: None
    scipy_io_stub.wavfile = wavfile_stub
    scipy_stub.io = scipy_io_stub
    sys.modules["scipy"] = scipy_stub
    sys.modules["scipy.io"] = scipy_io_stub
    sys.modules["scipy.io.wavfile"] = wavfile_stub
if "worker_auth" not in sys.modules:
    auth_stub = types.ModuleType("worker_auth")
    auth_stub.install_worker_auth = lambda app: None
    sys.modules["worker_auth"] = auth_stub

import importlib.util
spec = importlib.util.spec_from_file_location("cpu_main", MAIN_PATH)
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)

LAST_TMPDIR = {"path": None}


class KeepTempDir:
    def __enter__(self):
        path = tempfile.mkdtemp(prefix="vfx_stage4_")
        LAST_TMPDIR["path"] = path
        return path

    def __exit__(self, exc_type, exc, tb):
        return False


main.tempfile.TemporaryDirectory = KeepTempDir

FIXTURE_DIR = Path(tempfile.mkdtemp(prefix="vfx_stage4_fixtures_"))
FIXTURES = {}


def make_tone(name, frequency, amplitude):
    path = FIXTURE_DIR / name
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"sine=frequency={frequency}:duration=1.0:sample_rate=48000",
            "-af", f"volume={amplitude}",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=60,
    )
    FIXTURES[name] = str(path)


make_tone("voice.wav", 220, 0.25)
make_tone("bgm.wav", 110, 0.12)
make_tone("sfx.wav", 880, 0.08)


def fixture_download(url, dest_path, tg_cfg=None):
    source = FIXTURES.get(str(url or "").replace("fixture://", ""))
    if not source or not os.path.exists(source):
        return False
    shutil.copyfile(source, dest_path)
    return True


main.download_file = fixture_download


def make_request(medium, emotion):
    base_scene = {
        "duration_sec": 1.0,
        "routing_type": "STATIC",
        "camera_motion_type": "KEN_BURNS",
        "visual_medium": medium,
        "emotion": emotion,
        "camera_json": {"start_zoom": 1.0, "end_zoom": 1.06, "shake": False},
        "has_dialogue": False,
        "subtitle_text": "",
        "sfx_hint": [],
        "bgm_hint": {},
        "voice_audio_url": "fixture://voice.wav",
        "bgm_track_url": "fixture://bgm.wav",
        "sfx_tracks": [
            main.SfxTrackItem(sfx_code="FIXTURE_SFX", audio_url="fixture://sfx.wav", license="CC0")
        ],
    }
    scenes = [
        main.SceneManifestItem(
            scene_order=1,
            shot_order=1,
            transition_in="CUT",
            transition_out="FADE",
            **base_scene,
        ),
        main.SceneManifestItem(
            scene_order=2,
            shot_order=1,
            transition_in="FADE",
            transition_out="CUT",
            **base_scene,
        ),
    ]
    return main.FfmpegEpisodeRequest(
        project_id="vfx-stage4-project",
        episode_no=1,
        target_duration_sec=2.0,
        burn_subtitles=False,
        scenes_manifest=scenes,
        telegram_upload=main.TelegramUploadConfig(enabled=False),
    )


def ffprobe(path):
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "json", path,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout)
    streams = [s for s in data.get("streams", []) if s.get("width")]
    stream = streams[0] if streams else {}
    return {
        "duration_sec": float(data.get("format", {}).get("duration", 0)),
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "fps": str(stream.get("r_frame_rate", "")),
    }


def find_master(tmpdir):
    candidates = sorted(Path(tmpdir).glob("proj_*_ep_*_master.mp4"))
    if not candidates:
        raise RuntimeError("rendered master not found")
    return candidates[-1]


def render(medium, emotion, enabled):
    os.environ["VFX_ENABLED"] = "1" if enabled else "0"
    response = main.render_episode(make_request(medium, emotion))
    master = find_master(LAST_TMPDIR["path"])
    probe = ffprobe(master)
    stats = response["audio_stats"]
    return {
        "vfx_mode": response["vfx"]["mode"],
        "vfx_enabled": response["vfx"]["enabled"],
        "preset_mode": response["vfx"]["preset_mode"],
        "transition_count": response["vfx"]["transition_count"],
        "planned_duration_sec": response["duration_sec"],
        "probed_duration_sec": round(probe["duration_sec"], 3),
        "width": probe["width"],
        "height": probe["height"],
        "fps": probe["fps"],
        "integrated_lufs": stats.get("integrated_lufs"),
        "true_peak_db": stats.get("true_peak_db"),
        "clipping_detected": stats.get("clipping_detected"),
        "file_size_bytes": response["file_size_bytes"],
    }


def check(condition, label, results, medium):
    results.append({
        "medium": medium,
        "check": label,
        "pass": bool(condition),
    })


RENDER_FUNCTION_NAMES = {
    "render_episode",
    "render_single_scene_segment",
    "_with_vfx_scene_filter",
    "build_bgm_timeline",
    "measure_audio_stats",
    "select_audio_for_scenes",
    "summarize_audio_selection",
    "download_file",
    "probe_duration",
    "fit_voice_to_scene",
}


def function_source(path, names=None):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    chunks = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if names is None or node.name in names:
                chunks.append(ast.get_source_segment(source, node) or "")
    return "\n".join(chunks)


def main_entry():
    results = []
    samples = {}
    for medium in MEDIUMS:
        emotion = EMOTIONS[medium]
        off = render(medium, emotion, False)
        on = render(medium, emotion, True)
        samples[medium] = {"off": off, "on": on}

        duration_delta = abs(on["probed_duration_sec"] - off["probed_duration_sec"])
        loudness_delta = abs((on["integrated_lufs"] or 0) - (off["integrated_lufs"] or 0))
        check(off["vfx_mode"] == "concat", "off_mode_concat", results, medium)
        check(on["vfx_mode"] == "xfade", "on_mode_xfade", results, medium)
        check(duration_delta <= 0.05, f"duration_delta_le_0_05 ({duration_delta:.3f}s)", results, medium)
        check(loudness_delta <= 0.1, f"loudness_delta_le_0_1 ({loudness_delta:.3f} LUFS)", results, medium)
        for label, payload in (("off", off), ("on", on)):
            check(payload["width"] == 1280 and payload["height"] == 720, f"{label}_resolution_1280x720", results, medium)
            check(payload["fps"] == "24/1", f"{label}_fps_24", results, medium)
            check(abs((payload["integrated_lufs"] or 0) + 16.0) <= 0.5, f"{label}_lufs_target", results, medium)
            check((payload["true_peak_db"] or -99) <= -1.5, f"{label}_true_peak_limit", results, medium)
            check(payload["clipping_detected"] is False, f"{label}_no_clipping", results, medium)
        check(on["transition_count"] <= 4, "transition_cap", results, medium)

    render_source = function_source(MAIN_PATH, RENDER_FUNCTION_NAMES)
    vfx_source = function_source(VFX_PATH)
    gpu_calls = "cuda" in (render_source + "\n" + vfx_source).lower()
    check(not gpu_calls, "no_gpu_calls_in_cpu_render_path", results, "ALL")

    failed = [row for row in results if not row["pass"]]
    report = {
        "stage": "Stage 4 CPU VFX verification",
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "preset_mode": "safe",
        "samples": samples,
        "checks": results,
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "gate": "PASS" if not failed else "FAIL",
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"gate": report["gate"], "passed": report["passed"], "failed": report["failed"]}))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main_entry())
