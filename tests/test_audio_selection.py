import ast
import pathlib
import re
import types
from typing import Any, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN = ROOT / "main.py"
SOURCE = MAIN.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


class SfxTrackItem:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class AudioCandidate:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class SceneManifestItem:
    pass


class FfmpegEpisodeRequest:
    pass


def load_functions(*names):
    wanted = set(names) | {
        "_normalize_audio_token",
        "_is_commercial_license_allowed",
        "_candidate_score",
        "_select_bgm_candidate",
        "_select_sfx_candidate",
        "_audio_log_row",
    }
    nodes = []
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            node.decorator_list = []
            nodes.append(node)
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "__builtins__": __builtins__,
        "re": re,
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "Tuple": Tuple,
        "AudioCandidate": AudioCandidate,
        "SfxTrackItem": SfxTrackItem,
        "SceneManifestItem": SceneManifestItem,
        "FfmpegEpisodeRequest": FfmpegEpisodeRequest,
        "AUDIO_LICENSE_ALLOWLIST": {
            "cc0",
            "public_domain",
            "royalty_free",
            "cc_by",
            "cc_by_4_0",
            "cc_by_sa",
            "cc_by_sa_4_0",
        },
        "AUDIO_LICENSE_DENYLIST": {
            "cc_by_nc",
            "cc_by_nc_4_0",
            "cc_by_nc_sa",
            "cc_by_nc_sa_4_0",
            "nc",
            "noncommercial",
            "non_commercial",
        },
        "DEFAULT_BGM_TRACK": "PIXABAY_YT_AMBIENT_01",
        "DEFAULT_BGM_URL": "https://example.test/default.wav",
        "DEFAULT_BGM_LICENSE": "CC0",
        "AUDIO_ANTI_REPEAT_ENABLED": True,
        "DEFAULT_AUDIO_COOLDOWN_EPISODES": 8,
        "DEFAULT_AUDIO_COOLDOWN_SCENES": 2,
        "DEFAULT_SFX_MAX_PER_EPISODE": 12,
        "DEFAULT_SFX_MAX_PER_SCENE": 3,
    }
    exec(compile(module, str(MAIN), "exec"), namespace)
    return namespace


def test_license_gate_allows_commercial_and_rejects_noncommercial():
    namespace = load_functions("_is_commercial_license_allowed")
    check = namespace["_is_commercial_license_allowed"]
    assert check("CC0") is True
    assert check("royalty_free") is True
    assert check("CC-BY-4.0") is True
    assert check("CC-BY-NC-4.0") is False
    assert check("non-commercial") is False
    assert check("") is False
    assert check("unknown") is False


def test_bgm_selection_avoids_previous_and_prefers_not_recent():
    namespace = load_functions("select_audio_for_scenes")
    req = types.SimpleNamespace(
        project_id="p1",
        episode_no=2,
        audio_selection=types.SimpleNamespace(
            bgm_candidates=[
                types.SimpleNamespace(
                    id=None,
                    track_name="recent",
                    genre="default_ambient",
                    mood="neutral",
                    file_url="https://example.test/recent.wav",
                    license="CC0",
                    attribution_required=False,
                    usage_count=0,
                ),
                types.SimpleNamespace(
                    id=None,
                    track_name="fresh",
                    genre="default_ambient",
                    mood="neutral",
                    file_url="https://example.test/fresh.wav",
                    license="CC0",
                    attribution_required=False,
                    usage_count=1,
                ),
            ],
            sfx_candidates=[],
            recent_usage=[
                types.SimpleNamespace(
                    audio_type="BGM",
                    resolved_url="https://example.test/recent.wav",
                    episode_no=1,
                )
            ],
            cooldown_episodes=8,
            cooldown_scenes=2,
            license_allowlist=[],
            sfx_max_per_episode=12,
            sfx_max_per_scene=3,
        ),
    )
    scene = types.SimpleNamespace(
        scene_order=1,
        bgm_hint={"category": "default_ambient", "mood": "neutral"},
        sfx_hint=[],
        bgm_track_url=None,
        bgm_tier=None,
        sfx_tracks=[],
    )
    logs = namespace["select_audio_for_scenes"](req, [scene])
    assert scene.bgm_track_url == "https://example.test/fresh.wav"
    assert logs[0]["license"] == "CC0"
    assert logs[0]["fallback_tier"] == "TIER_1_EXACT_CATEGORY_MOOD"


def test_sfx_rejects_noncommercial_and_respects_episode_cap():
    namespace = load_functions("select_audio_for_scenes")
    req = types.SimpleNamespace(
        project_id="p1",
        episode_no=1,
        audio_selection=types.SimpleNamespace(
            bgm_candidates=[],
            sfx_candidates=[
                types.SimpleNamespace(
                    id=None,
                    sfx_name="rain",
                    category="weather",
                    file_url="https://example.test/rain.wav",
                    license="CC0",
                    attribution_required=False,
                    usage_count=0,
                ),
                types.SimpleNamespace(
                    id=None,
                    sfx_name="bell",
                    category="weather",
                    file_url="https://example.test/bell.wav",
                    license="CC-BY-NC-4.0",
                    attribution_required=False,
                    usage_count=0,
                ),
            ],
            recent_usage=[],
            cooldown_episodes=8,
            cooldown_scenes=2,
            license_allowlist=[],
            sfx_max_per_episode=1,
            sfx_max_per_scene=3,
        ),
    )
    scene = types.SimpleNamespace(
        scene_order=1,
        bgm_hint={"category": "cinematic_anime", "mood": "neutral"},
        sfx_hint=["rain", "bell"],
        bgm_track_url=None,
        bgm_tier=None,
        sfx_tracks=[],
    )
    logs = namespace["select_audio_for_scenes"](req, [scene])
    assert len(scene.sfx_tracks) == 1
    assert scene.sfx_tracks[0].audio_url == "https://example.test/rain.wav"
    sfx_logs = [row for row in logs if row["audio_type"] == "SFX"]
    assert len(sfx_logs) == 1
    assert sfx_logs[0]["license"] == "CC0"


def test_mastering_targets_are_commercial_safe():
    assert "-16 LUFS" in SOURCE or "I=-16" in SOURCE
    assert "I=-18" in SOURCE
    assert "TP=-1.5" in SOURCE
    assert "alimiter=limit=0.8414" in SOURCE
    assert "target_loudness_lufs: float = -16.0" in SOURCE


def _audio_candidate(kind: str, idx: int):
    return types.SimpleNamespace(
        id=None,
        track_name=f"{kind}{idx}" if kind == "BGM" else None,
        sfx_name=f"{kind}{idx}" if kind == "SFX" else None,
        genre="cinematic_anime" if kind == "BGM" else None,
        mood="neutral" if kind == "BGM" else None,
        category="weather" if kind == "SFX" else None,
        file_url=f"https://example.test/{kind.lower()}{idx}.wav",
        license="CC0",
        attribution_required=False,
        usage_count=0,
    )


def test_cooldown_window_has_no_repeats_when_capacity_is_sufficient():
    namespace = load_functions("select_audio_for_scenes")
    select = namespace["select_audio_for_scenes"]
    bgm = [_audio_candidate("BGM", i) for i in range(40)]
    sfx = [_audio_candidate("SFX", i) for i in range(40)]
    recent = []
    for episode_no in range(1, 101):
        req = types.SimpleNamespace(
            project_id="p1",
            episode_no=episode_no,
            audio_selection=types.SimpleNamespace(
                bgm_candidates=bgm,
                sfx_candidates=sfx,
                recent_usage=list(recent),
                cooldown_episodes=8,
                cooldown_scenes=2,
                license_allowlist=[],
                sfx_max_per_episode=12,
                sfx_max_per_scene=3,
            ),
        )
        scenes = [
            types.SimpleNamespace(
                scene_order=scene_order,
                bgm_hint={"category": "cinematic_anime", "mood": "neutral"},
                sfx_hint=["rain"],
                bgm_track_url=None,
                bgm_tier=None,
                sfx_tracks=[],
            )
            for scene_order in range(1, 6)
        ]
        logs = select(req, scenes)
        current = [
            (row["audio_type"], row["resolved_url"])
            for row in logs
            if row.get("resolved_url")
        ]
        for audio_type, url in current:
            for old in recent:
                assert not (
                    audio_type == old.audio_type
                    and url == old.resolved_url
                    and episode_no - old.episode_no <= 8
                ), (episode_no, audio_type, url, old.episode_no)
        recent.extend(
            types.SimpleNamespace(
                audio_type=audio_type,
                resolved_url=url,
                episode_no=episode_no,
            )
            for audio_type, url in current
        )


def test_cooldown_gracefully_reuses_least_recent_when_pool_is_exhausted():
    namespace = load_functions("select_audio_for_scenes")
    select = namespace["select_audio_for_scenes"]
    bgm = [_audio_candidate("BGM", i) for i in range(3)]
    sfx = [_audio_candidate("SFX", i) for i in range(3)]
    recent = []
    for episode_no in range(1, 4):
        req = types.SimpleNamespace(
            project_id="p1",
            episode_no=episode_no,
            audio_selection=types.SimpleNamespace(
                bgm_candidates=bgm,
                sfx_candidates=sfx,
                recent_usage=list(recent),
                cooldown_episodes=8,
                cooldown_scenes=2,
                license_allowlist=[],
                sfx_max_per_episode=12,
                sfx_max_per_scene=3,
            ),
        )
        scenes = [
            types.SimpleNamespace(
                scene_order=scene_order,
                bgm_hint={"category": "cinematic_anime", "mood": "neutral"},
                sfx_hint=["rain"],
                bgm_track_url=None,
                bgm_tier=None,
                sfx_tracks=[],
            )
            for scene_order in range(1, 6)
        ]
        logs = select(req, scenes)
        assert all(scene.bgm_track_url for scene in scenes)
        recent.extend(
            types.SimpleNamespace(
                audio_type=row["audio_type"],
                resolved_url=row["resolved_url"],
                episode_no=episode_no,
            )
            for row in logs
            if row.get("resolved_url")
        )


def test_anti_repeat_flag_disables_cpu_selection():
    namespace = load_functions("select_audio_for_scenes")
    namespace["AUDIO_ANTI_REPEAT_ENABLED"] = False
    select = namespace["select_audio_for_scenes"]
    req = types.SimpleNamespace(
        project_id="p1",
        episode_no=1,
        audio_selection=types.SimpleNamespace(
            bgm_candidates=[_audio_candidate("BGM", 0)],
            sfx_candidates=[_audio_candidate("SFX", 0)],
            recent_usage=[],
            cooldown_episodes=8,
            cooldown_scenes=2,
            license_allowlist=[],
            sfx_max_per_episode=12,
            sfx_max_per_scene=3,
        ),
    )
    scene = types.SimpleNamespace(
        scene_order=1,
        bgm_hint={"category": "cinematic_anime", "mood": "neutral"},
        sfx_hint=["rain"],
        bgm_track_url=None,
        bgm_tier=None,
        sfx_tracks=[],
    )
    logs = select(req, [scene])
    assert logs == []
    assert scene.bgm_track_url is None
    assert scene.sfx_tracks == []
