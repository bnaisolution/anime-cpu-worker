import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import vfx_engine as vfx  # noqa: E402


class Scene:
    def __init__(self, **kwargs):
        self.scene_order = kwargs.pop("scene_order", 1)
        self.duration_sec = kwargs.pop("duration_sec", 5.0)
        self.routing_type = kwargs.pop("routing_type", "STATIC")
        self.camera_motion_type = kwargs.pop("camera_motion_type", "KEN_BURNS")
        self.transition_in = kwargs.pop("transition_in", None)
        self.transition_out = kwargs.pop("transition_out", None)
        self.camera_json = kwargs.pop("camera_json", None)
        self.scene_state_json = kwargs.pop("scene_state_json", None)
        self.continuity_json = kwargs.pop("continuity_json", None)
        self.__dict__.update(kwargs)


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch):
    for name in (
        "VFX_ENABLED",
        "VFX_PRESET_MODE",
        "VFX_MAX_TRANSITIONS",
        "VFX_TRANSITION_SEC",
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_flag_is_off_and_builders_fall_back_to_legacy():
    assert vfx.is_enabled() is False
    scene = Scene(emotion="anger", visual_medium="ANIME")
    assert vfx.build_scene_filter(scene) == ""
    plan = vfx.build_video_plan(
        [
            {"path": "a.mp4", "duration_sec": 5.0, "scene": scene},
            {"path": "b.mp4", "duration_sec": 5.0, "scene": scene},
        ]
    )
    assert plan["mode"] == "concat"
    assert plan["filter_complex"] is None
    assert plan["output_label"] is None
    assert plan["transition_count"] == 0


def test_flag_on_builds_emotion_medium_and_motion_filters(monkeypatch):
    monkeypatch.setenv("VFX_ENABLED", "true")
    monkeypatch.setenv("VFX_PRESET_MODE", "safe")
    scene = Scene(
        emotion="anger",
        visual_medium="ANIME",
        camera_motion_type="KEN_BURNS",
        duration_sec=6.0,
    )
    assert vfx.is_enabled() is True
    assert vfx.has_vfx_metadata(scene) is True
    filters = vfx.build_scene_filter(scene, total_frames=144)
    assert "eq=contrast=" in filters
    assert "zoompan=z=" in filters
    assert "d=1:s=1280x720:fps=24" in filters
    assert "crop=iw:ih" in filters
    assert "brightness=0.18" not in filters


def test_missing_vfx_metadata_keeps_legacy_path(monkeypatch):
    monkeypatch.setenv("VFX_ENABLED", "true")
    scene = Scene()
    assert vfx.has_vfx_metadata(scene) is False
    assert vfx.build_scene_filter(scene) == ""
    plan = vfx.build_video_plan(
        [
            {"path": "a.mp4", "duration_sec": 5.0, "scene": scene},
            {"path": "b.mp4", "duration_sec": 5.0, "scene": scene},
        ]
    )
    assert plan["mode"] == "concat"


def test_medium_mapping_and_full_color_grade():
    assert vfx.normalize_medium("real_human") == "LIVE_ACTION"
    assert vfx.normalize_medium("korean comic") == "MANHWA"
    assert vfx.normalize_medium("cartoon") == "2D_ANIMATION"
    assert vfx.normalize_medium("unknown-family") == "ANIME"
    safe_grade = vfx.build_color_grade("CINEMATIC", "sadness", "safe")
    full_grade = vfx.build_color_grade("CINEMATIC", "sadness", "full")
    assert "eq=contrast=" in safe_grade
    assert "vignette=PI/" in safe_grade
    assert "colorbalance=" not in safe_grade
    assert "colorbalance=" in full_grade


def test_emotion_mapping_and_transitions():
    assert vfx.normalize_emotion("angry") == "anger"
    assert vfx.normalize_emotion("afraid") == "fear"
    wipe = vfx.transition_spec(Scene(transition_out="WIPE_LEFT"), "out")
    assert wipe["type"] == "wipeleft"
    cut = vfx.transition_spec(Scene(transition_out="CUT"), "out")
    assert cut["type"] == "cut"
    assert cut["explicit"] is True
    flash = vfx.transition_spec(Scene(transition_out="FLASH"), "out")
    assert flash["type"] == "fade"
    assert flash["effect"] == "flash"


def test_stage5_transition_enum_maps_to_ffmpeg_types():
    expected = {
        'CUT': 'cut',
        'FADE': 'fade',
        'DISSOLVE': 'dissolve',
        'WIPE_LEFT': 'wipeleft',
        'WIPE_RIGHT': 'wiperight',
        'SLIDE_UP': 'slideup',
        'SLIDE_DOWN': 'slidedown',
        'FLASH': 'fade',
        'WHIP_PAN': 'slideleft',
    }
    for value, ffmpeg_type in expected.items():
        spec = vfx.transition_spec(Scene(transition_out=value), 'out')
        if ffmpeg_type is None:
            assert spec is None, value
        else:
            assert spec['type'] == ffmpeg_type, value


def test_explicit_vfx_contract_overrides_medium_fallback(monkeypatch):
    monkeypatch.setenv('VFX_ENABLED', 'true')
    monkeypatch.setenv('VFX_PRESET_MODE', 'safe')
    scene = Scene(
        emotion='neutral',
        visual_medium='MANHWA',
        duration_sec=6.0,
        transition_out='WIPE_LEFT',
        camera_json={
            'start_zoom': 1.02,
            'end_zoom': 1.30,
            'pan_x': 0.0,
            'pan_y': 0.0,
            'shake': False,
            'focus': True,
            'speed': 1.0,
        },
    )
    plan = vfx.build_video_plan([
        {'path': 'a.mp4', 'duration_sec': 6.0, 'scene': scene},
        {'path': 'b.mp4', 'duration_sec': 6.0, 'scene': scene},
    ])
    assert 'xfade=transition=wipeleft' in plan['filter_complex']
    filters = vfx.build_scene_filter(scene, total_frames=144)
    assert "zoompan=z='1.020+(0.280)*(on/144)'" in filters
    assert 'crop=iw:ih' not in filters


def test_camera_json_pan_zoom_emits_when_ken_burns_base(monkeypatch):
    monkeypatch.setenv('VFX_ENABLED', 'true')
    monkeypatch.setenv('VFX_PRESET_MODE', 'safe')
    scene = Scene(
        emotion='neutral',
        visual_medium='ANIME',
        duration_sec=5.0,
        camera_motion_type='KEN_BURNS',
        camera_json={
            'start_zoom': 1.0,
            'end_zoom': 1.12,
            'pan_x': 0.5,
            'pan_y': -0.25,
            'speed': 1.0,
        },
    )
    camera_filter = vfx.build_camera_json_zoompan(scene, total_frames=120)
    assert 'zoompan=z=' in camera_filter
    assert 'iw-iw/zoom' in camera_filter
    assert 'ih-ih/zoom' in camera_filter
    assert '0.500' in camera_filter
    assert '-0.250' in camera_filter
    assert vfx.build_zoom_filter(scene, total_frames=120, base_filter=camera_filter) == ''


def test_absent_explicit_fields_fall_back_to_medium_rules(monkeypatch):
    monkeypatch.setenv('VFX_ENABLED', 'true')
    monkeypatch.setenv('VFX_PRESET_MODE', 'safe')
    scene = Scene(emotion='neutral', visual_medium='ANIME', duration_sec=5.0)
    assert vfx.transition_spec(scene, 'out')['type'] == 'dissolve'
    assert 'zoompan=z=' in vfx.build_scene_filter(scene, total_frames=120)


def test_null_explicit_fields_match_legacy_subphase1_plan(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv('VFX_ENABLED', 'true')
    monkeypatch.setenv('VFX_PRESET_MODE', 'safe')
    legacy = SimpleNamespace(scene_order=1, duration_sec=5.0, routing_type='STATIC', camera_motion_type='KEN_BURNS', emotion='neutral', visual_medium='ANIME')
    explicit_null = Scene(emotion='neutral', visual_medium='ANIME', duration_sec=5.0, transition_in=None, transition_out=None, camera_json=None)
    legacy_plan = vfx.build_video_plan([
        {'path': 'a.mp4', 'duration_sec': 5.0, 'scene': legacy},
        {'path': 'b.mp4', 'duration_sec': 5.0, 'scene': legacy},
    ])
    explicit_null_plan = vfx.build_video_plan([
        {'path': 'a.mp4', 'duration_sec': 5.0, 'scene': explicit_null},
        {'path': 'b.mp4', 'duration_sec': 5.0, 'scene': explicit_null},
    ])
    assert explicit_null_plan == legacy_plan


def test_xfade_plan_preserves_timeline_with_tpad(monkeypatch):
    monkeypatch.setenv("VFX_ENABLED", "true")
    monkeypatch.setenv("VFX_PRESET_MODE", "safe")
    monkeypatch.setenv("VFX_MAX_TRANSITIONS", "2")
    monkeypatch.setenv("VFX_TRANSITION_SEC", "0.4")
    first = Scene(emotion="anger", duration_sec=5.0)
    second = Scene(emotion="neutral", duration_sec=5.0)
    plan = vfx.build_video_plan(
        [
            {"path": "a.mp4", "duration_sec": 5.0, "scene": first},
            {"path": "b.mp4", "duration_sec": 5.0, "scene": second},
        ]
    )
    assert plan["mode"] == "xfade"
    assert plan["output_label"] == "[x0]"
    assert plan["transition_count"] == 1
    assert "tpad=stop_mode=clone:stop_duration=0.400[v0]" in plan["filter_complex"]
    assert "xfade=transition=fade:duration=0.400:offset=4.600[x0]" in plan["filter_complex"]
    assert plan["transitions"][0]["effect"] == "flash"


def test_explicit_cut_stays_hard_cut(monkeypatch):
    monkeypatch.setenv("VFX_ENABLED", "true")
    monkeypatch.setenv("VFX_PRESET_MODE", "safe")
    scene = Scene(emotion="anger", visual_medium="ANIME", transition_out="CUT")
    plan = vfx.build_video_plan([
        {"path": "a.mp4", "duration_sec": 5.0, "scene": scene},
        {"path": "b.mp4", "duration_sec": 5.0, "scene": scene},
    ])
    assert plan["mode"] == "concat"
    assert plan["transition_count"] == 0
    assert plan["filter_complex"] is None


def test_explicit_late_fade_survives_transition_cap(monkeypatch):
    monkeypatch.setenv("VFX_ENABLED", "true")
    monkeypatch.setenv("VFX_PRESET_MODE", "safe")
    monkeypatch.setenv("VFX_MAX_TRANSITIONS", "2")
    scenes = [Scene(emotion="neutral", visual_medium="ANIME") for _ in range(6)]
    scenes[4] = Scene(emotion="neutral", visual_medium="ANIME", transition_out="FADE")
    plan = vfx.build_video_plan([
        {"path": f"{i}.mp4", "duration_sec": 5.0, "scene": scene}
        for i, scene in enumerate(scenes)
    ])
    assert plan["mode"] == "xfade"
    assert plan["transition_count"] == 2
    assert any(t["from"] == 4 and t["to"] == 5 and t["type"] == "fade" for t in plan["transitions"])


def test_vfx_max_transitions_env_overrides_default(monkeypatch):
    monkeypatch.setenv("VFX_ENABLED", "true")
    monkeypatch.setenv("VFX_PRESET_MODE", "full")
    monkeypatch.setenv("VFX_MAX_TRANSITIONS", "1")
    scenes = [Scene(emotion="neutral", visual_medium="ANIME") for _ in range(4)]
    plan = vfx.build_video_plan([
        {"path": f"{i}.mp4", "duration_sec": 5.0, "scene": scene}
        for i, scene in enumerate(scenes)
    ])
    assert plan["transition_count"] == 1
    assert plan["max_transitions"] == 1


def test_transition_cap_falls_back_to_cut(monkeypatch):
    monkeypatch.setenv("VFX_ENABLED", "true")
    scene = Scene(emotion="anger")
    plan = vfx.build_video_plan(
        [
            {"path": "a.mp4", "duration_sec": 5.0, "scene": scene},
            {"path": "b.mp4", "duration_sec": 5.0, "scene": scene},
        ],
        max_count=0,
    )
    assert plan["mode"] == "concat"
    assert plan["transition_count"] == 0


def test_summary_is_compact_and_env_driven(monkeypatch):
    monkeypatch.setenv("VFX_ENABLED", "true")
    monkeypatch.setenv("VFX_PRESET_MODE", "full")
    monkeypatch.setenv("VFX_MAX_TRANSITIONS", "3")
    assert vfx.summary() == {
        "enabled": True,
        "preset_mode": "full",
        "max_transitions": 3,
        "transition_sec": 0.4,
    }
