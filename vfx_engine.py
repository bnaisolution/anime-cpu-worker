import os
import re
from typing import Any, Dict, List, Optional

DISABLED_VALUES = {"0", "false", "no", "off"}
PRESET_MODES = {"off", "safe", "full"}
DEFAULT_MAX_TRANSITIONS = {"safe": 6, "full": 8}
DEFAULT_TRANSITION_SEC = 0.4
DEFAULT_SCENE_DURATION = 5.0
DEFAULT_MEDIUM = "ANIME"

MEDIUM_ALIASES = {
    "ANIME": "ANIME",
    "ANIMATION": "ANIME",
    "JAPANESE_ANIMATION": "ANIME",
    "MANHWA": "MANHWA",
    "KOREAN_COMIC": "MANHWA",
    "3D": "3D",
    "3D_ANIMATION": "3D",
    "CGI": "3D",
    "2D": "2D_ANIMATION",
    "2D_ANIMATION": "2D_ANIMATION",
    "CARTOON": "2D_ANIMATION",
    "REAL": "LIVE_ACTION",
    "REAL_HUMAN": "LIVE_ACTION",
    "LIVE": "LIVE_ACTION",
    "LIVE_ACTION": "LIVE_ACTION",
    "PHOTO": "LIVE_ACTION",
    "FILM": "CINEMATIC",
    "CINEMATIC": "CINEMATIC",
    "HYBRID": "HYBRID",
    "MIXED": "HYBRID",
}

MEDIUM_GRADE = {
    "ANIME": {"contrast": 1.10, "saturation": 1.14, "gamma": 1.00, "brightness": 0.000, "vignette": 0.18, "colorbalance": ""},
    "MANHWA": {"contrast": 1.16, "saturation": 0.84, "gamma": 0.99, "brightness": 0.000, "vignette": 0.20, "colorbalance": ""},
    "3D": {"contrast": 1.04, "saturation": 1.00, "gamma": 1.00, "brightness": 0.000, "vignette": 0.12, "colorbalance": "0.03:-0.02:0.02:-0.02:0.02:-0.03"},
    "2D_ANIMATION": {"contrast": 1.12, "saturation": 1.20, "gamma": 1.00, "brightness": 0.000, "vignette": 0.14, "colorbalance": ""},
    "LIVE_ACTION": {"contrast": 1.05, "saturation": 0.98, "gamma": 1.00, "brightness": 0.000, "vignette": 0.16, "colorbalance": ""},
    "CINEMATIC": {"contrast": 1.12, "saturation": 0.94, "gamma": 0.98, "brightness": -0.010, "vignette": 0.26, "colorbalance": "0.05:-0.02:0.03:-0.02:0.02:-0.05"},
    "HYBRID": {"contrast": 1.08, "saturation": 1.06, "gamma": 0.99, "brightness": 0.000, "vignette": 0.16, "colorbalance": ""},
}

EMOTION_ALIASES = {
    "NEUTRAL": "neutral",
    "CALM": "neutral",
    "HAPPY": "joy",
    "JOY": "joy",
    "ANGER": "anger",
    "ANGRY": "anger",
    "SAD": "sadness",
    "SADNESS": "sadness",
    "FEAR": "fear",
    "AFRAID": "fear",
    "SCARED": "fear",
    "SURPRISE": "surprise",
}

EMOTION_GRADE = {
    "neutral": {"contrast": 0.02, "saturation": 0.00, "gamma": 0.00, "brightness": 0.000, "vignette": 0.00},
    "anger": {"contrast": 0.06, "saturation": 0.06, "gamma": -0.03, "brightness": -0.010, "vignette": 0.04},
    "joy": {"contrast": 0.02, "saturation": 0.06, "gamma": 0.01, "brightness": 0.015, "vignette": 0.00},
    "sadness": {"contrast": -0.02, "saturation": -0.14, "gamma": 0.03, "brightness": -0.005, "vignette": 0.06},
    "fear": {"contrast": 0.03, "saturation": -0.18, "gamma": 0.02, "brightness": -0.010, "vignette": 0.18},
    "surprise": {"contrast": 0.04, "saturation": 0.03, "gamma": 0.00, "brightness": 0.010, "vignette": 0.02},
}

TRANSITION_ALIASES = {
    "CUT": "cut",
    "NONE": "cut",
    "HARD_CUT": "cut",
    "FADE": "fade",
    "FADE_BLACK": "fadeblack",
    "FADEBLACK": "fadeblack",
    "DISSOLVE": "dissolve",
    "WIPE_LEFT": "wipeleft",
    "WIPELEFT": "wipeleft",
    "WIPE_RIGHT": "wiperight",
    "WIPERIGHT": "wiperight",
    "SLIDE_UP": "slideup",
    "SLIDEUP": "slideup",
    "SLIDE_DOWN": "slidedown",
    "SLIDEDOWN": "slidedown",
    "WHIP_PAN": "slideleft",
    "WHIPPAN": "slideleft",
    "FLASH": "fade",
    "RADIAL": "radial",
}

MEDIUM_TRANSITIONS = {
    "ANIME": "dissolve",
    "MANHWA": "slideup",
    "3D": "dissolve",
    "2D_ANIMATION": "wipeleft",
    "LIVE_ACTION": "fade",
    "CINEMATIC": "fade",
    "HYBRID": "dissolve",
}


def _token(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", str(value or "").upper()).strip("_")


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() not in DISABLED_VALUES


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)).strip())
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)).strip())
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def is_enabled() -> bool:
    return _env_bool("VFX_ENABLED", False)


def preset_mode() -> str:
    mode = os.getenv("VFX_PRESET_MODE", "safe").strip().lower()
    return mode if mode in PRESET_MODES else "safe"


def max_transitions() -> int:
    default = DEFAULT_MAX_TRANSITIONS.get(preset_mode(), DEFAULT_MAX_TRANSITIONS["safe"])
    return _env_int("VFX_MAX_TRANSITIONS", default, 0, 16)


def transition_seconds() -> float:
    return _env_float("VFX_TRANSITION_SEC", DEFAULT_TRANSITION_SEC, 0.1, 1.5)


def summary() -> Dict[str, Any]:
    return {
        "enabled": is_enabled(),
        "preset_mode": preset_mode(),
        "max_transitions": max_transitions(),
        "transition_sec": transition_seconds(),
    }


def normalize_medium(value: Any) -> str:
    token = _token(value)
    if token in MEDIUM_ALIASES:
        return MEDIUM_ALIASES[token]
    if "MANHWA" in token:
        return "MANHWA"
    if "2D" in token or "CARTOON" in token:
        return "2D_ANIMATION"
    if "3D" in token or "CGI" in token:
        return "3D"
    if "ANIME" in token:
        return "ANIME"
    if "CINEMATIC" in token or "FILM" in token:
        return "CINEMATIC"
    if "LIVE" in token or "HUMAN" in token or "REAL" in token or "PHOTO" in token:
        return "LIVE_ACTION"
    if "HYBRID" in token or "MIXED" in token:
        return "HYBRID"
    return DEFAULT_MEDIUM


def normalize_emotion(value: Any) -> str:
    token = _token(value)
    return EMOTION_ALIASES.get(token, "neutral")


def _scene_value(scene: Any, *keys: str) -> Any:
    if scene is None:
        return None
    for key in keys:
        if isinstance(scene, dict):
            value = scene.get(key)
        else:
            value = getattr(scene, key, None)
        if value is not None and value != "":
            return value
    return None


def _has_scene_value(scene: Any, *keys: str) -> bool:
    return _scene_value(scene, *keys) is not None


def _json_value(scene: Any, *keys: str) -> Any:
    for container_name in ("scene_state_json", "continuity_json", "camera_json", "shot_manifest"):
        container = _scene_value(scene, container_name)
        candidates = container if isinstance(container, list) else [container]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            for key in keys:
                value = candidate.get(key)
                if value is not None and value != "":
                    return value
    return None


def _has_json_value(scene: Any, *keys: str) -> bool:
    return _json_value(scene, *keys) is not None


def resolve_emotion(scene: Any) -> str:
    value = _scene_value(scene, "emotion") or _json_value(scene, "emotion")
    return normalize_emotion(value)


def resolve_visual_medium(scene: Any) -> str:
    value = _scene_value(scene, "visual_medium", "medium", "visual_medium_hint") or _json_value(
        scene, "visual_medium", "medium"
    )
    return normalize_medium(value)


def resolve_camera_motion_type(scene: Any) -> str:
    value = _scene_value(scene, "camera_motion_type") or _json_value(scene, "camera_motion_type")
    token = _token(value or "KEN_BURNS")
    return token if token else "KEN_BURNS"


def resolve_routing_type(scene: Any) -> str:
    value = _scene_value(scene, "routing_type") or _json_value(scene, "routing_type")
    token = _token(value or "STATIC")
    return token if token else "STATIC"


def resolve_duration_sec(scene: Any) -> float:
    value = _scene_value(scene, "duration_sec") or _json_value(scene, "duration_sec")
    try:
        duration = float(value)
    except (TypeError, ValueError):
        duration = DEFAULT_SCENE_DURATION
    return max(0.5, min(60.0, duration))


def has_vfx_metadata(scene: Any) -> bool:
    if _has_json_value(scene, "transition_in", "transition_out"):
        return True
    if resolve_camera_motion_type(scene) not in {"KEN_BURNS", "STATIC", "NONE", "ZOOM"}:
        return True
    if resolve_routing_type(scene) not in {"STATIC", "NONE"}:
        return True
    camera_json = _scene_value(scene, "camera_json") or _json_value(scene, "camera_json")
    if isinstance(camera_json, dict):
        for key in ("start_zoom", "end_zoom", "pan_x", "pan_y", "shake", "focus", "speed"):
            if camera_json.get(key) not in (None, "", False, 0, 0.0):
                return True
    if _has_scene_value(scene, "emotion", "visual_medium", "medium", "visual_medium_hint"):
        return True
    return False


def map_transition(value: Any) -> str:
    token = _token(value)
    return TRANSITION_ALIASES.get(token, "cut")


def _default_transition(scene: Any) -> str:
    emotion = resolve_emotion(scene)
    if emotion == "anger":
        return "fade"
    if emotion == "fear":
        return "fadeblack"
    return MEDIUM_TRANSITIONS.get(resolve_visual_medium(scene), "dissolve")


def transition_spec(scene: Any, direction: str, seconds: Optional[float] = None) -> Dict[str, Any]:
    key = f"transition_{direction}"
    explicit = _scene_value(scene, key) or _json_value(scene, key)
    has_explicit = explicit is not None
    canonical = map_transition(explicit) if has_explicit else _default_transition(scene)
    effect = "flash" if _token(explicit) == "FLASH" or canonical == "fade" and resolve_emotion(scene) == "anger" else None
    duration = transition_seconds() if seconds is None else max(0.1, min(1.5, float(seconds)))
    return {
        "type": canonical,
        "duration": round(duration, 3),
        "effect": effect,
        "explicit": has_explicit,
    }


def build_color_grade(medium: Any, emotion: Any, mode: Optional[str] = None) -> str:
    current_mode = preset_mode() if mode is None else mode
    family = normalize_medium(medium)
    base = dict(MEDIUM_GRADE[family])
    modifier = EMOTION_GRADE.get(normalize_emotion(emotion), {})
    for key in ("contrast", "saturation", "gamma", "brightness", "vignette"):
        base[key] = float(base[key]) + float(modifier.get(key, 0.0))
    base["contrast"] = max(0.80, min(1.40, base["contrast"]))
    base["saturation"] = max(0.40, min(1.50, base["saturation"]))
    base["gamma"] = max(0.85, min(1.15, base["gamma"]))
    base["brightness"] = max(-0.08, min(0.08, base["brightness"]))
    filters = [
        "eq=contrast={:.3f}:saturation={:.3f}:gamma={:.3f}:brightness={:.3f}".format(
            base["contrast"], base["saturation"], base["gamma"], base["brightness"]
        )
    ]
    if current_mode == "full" and base.get("colorbalance"):
        filters.append(f"colorbalance={base['colorbalance']}")
    if base["vignette"] > 0.01:
        denominator = 6 if base["vignette"] <= 0.15 else 5 if base["vignette"] <= 0.25 else 4
        filters.append(f"vignette=PI/{denominator}")
    return ",".join(filters)


def _camera_json_choreography(camera_json: Any) -> bool:
    if not isinstance(camera_json, dict):
        return False
    try:
        start = float(camera_json.get("start_zoom", 1.0) or 1.0)
        end = float(camera_json.get("end_zoom", 1.0) or 1.0)
        pan_x = float(camera_json.get("pan_x", 0) or 0)
        pan_y = float(camera_json.get("pan_y", 0) or 0)
    except (TypeError, ValueError):
        return False
    return abs(end - start) >= 0.01 or abs(pan_x) >= 0.01 or abs(pan_y) >= 0.01


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def build_camera_json_zoompan(
    scene: Any,
    total_frames: Optional[int] = None,
    frame_mode: str = "source",
) -> str:
    """Translate camera_json pan/zoom/tilt into a zoompan filter."""
    camera_json = _scene_value(scene, "camera_json") or _json_value(scene, "camera_json")
    if not _camera_json_choreography(camera_json):
        return ""
    try:
        start = _clamp(float(camera_json.get("start_zoom", 1.0) or 1.0), 1.0, 1.60)
        end = _clamp(float(camera_json.get("end_zoom", 1.12) or 1.12), 1.0, 1.60)
        pan_x = _clamp(float(camera_json.get("pan_x", 0) or 0), -1.0, 1.0)
        pan_y = _clamp(float(camera_json.get("pan_y", 0) or 0), -1.0, 1.0)
        speed = _clamp(float(camera_json.get("speed", 1) or 1), 0.25, 4.0)
    except (TypeError, ValueError):
        return ""
    frames = max(24, int(total_frames or round(resolve_duration_sec(scene) * 24)))
    progress = f"(on/{frames})" if abs(speed - 1.0) < 0.001 else f"min(1,({speed:.3f})*on/{frames})"
    z_expression = f"{start:.3f}+({end - start:.3f})*{progress}"
    if abs(pan_x) < 0.001:
        x_expression = "iw/2-(iw/zoom/2)"
    else:
        x_expression = (
            f"(iw-iw/zoom)*min(max(0.5+({pan_x:.3f})*{progress},0),1)"
        )
    if abs(pan_y) < 0.001:
        y_expression = "ih/2-(ih/zoom/2)"
    else:
        y_expression = (
            f"(ih-ih/zoom)*min(max(0.5+({pan_y:.3f})*{progress},0),1)"
        )
    depth = frames if frame_mode == "source" else 1
    return (
        f"zoompan=z='{z_expression}':x='{x_expression}':y='{y_expression}':"
        f"d={depth}:s=1280x720:fps=24"
    )


def build_zoom_filter(
    scene: Any,
    total_frames: Optional[int] = None,
    base_filter: str = "",
    mode: Optional[str] = None,
) -> str:
    current_mode = preset_mode() if mode is None else mode
    if current_mode == "off":
        return ""
    base_has_zoom = "zoompan" in str(base_filter or "")
    camera_filter = build_camera_json_zoompan(
        scene, total_frames=total_frames, frame_mode="output"
    )
    if camera_filter:
        return "" if base_has_zoom else camera_filter
    if base_has_zoom:
        return ""
    camera_json = _scene_value(scene, "camera_json") or _json_value(scene, "camera_json")
    camera = resolve_camera_motion_type(scene)
    if isinstance(camera_json, dict):
        try:
            start = float(camera_json.get("start_zoom", 1.0))
            end = float(camera_json.get("end_zoom", 1.12))
        except (TypeError, ValueError):
            start, end = 1.0, 1.12
    elif camera in {"KEN_BURNS", "ZOOM", "PUSH_IN"}:
        start, end = 1.0, 1.18
    elif camera == "PULL_OUT":
        start, end = 1.18, 1.0
    else:
        return ""
    start = max(1.0, min(1.60, start))
    end = max(1.0, min(1.60, end))
    if abs(end - start) < 0.01:
        return ""
    frames = max(24, int(total_frames or round(resolve_duration_sec(scene) * 24)))
    z_expression = f"{start:.3f}+({end - start:.3f})*(on/{frames})"
    return (
        f"zoompan=z='{z_expression}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d=1:s=1280x720:fps=24"
    )


def build_impact_shake_filter(scene: Any, mode: Optional[str] = None) -> str:
    current_mode = preset_mode() if mode is None else mode
    if current_mode == "off":
        return ""
    camera_json = _scene_value(scene, "camera_json") or _json_value(scene, "camera_json")
    requested = isinstance(camera_json, dict) and camera_json.get("shake") not in (None, False, 0, 0.0, "")
    emotion = resolve_emotion(scene)
    if not requested and emotion not in {"anger", "fear"}:
        return ""
    duration = resolve_duration_sec(scene)
    start = max(0.0, duration * 0.55)
    end = min(duration, start + 0.35)
    amplitude = 6.0 if emotion == "anger" else 3.5
    return (
        f"crop=iw:ih:'if(between(t,{start:.3f},{end:.3f}),{amplitude:.1f}*sin(t*80),0)':"
        f"'if(between(t,{start:.3f},{end:.3f}),{amplitude * 0.7:.1f}*cos(t*70),0)'"
    )


def build_flash_filter(scene: Any, mode: Optional[str] = None) -> str:
    current_mode = preset_mode() if mode is None else mode
    if current_mode == "off":
        return ""
    explicit_out = _scene_value(scene, "transition_out") or _json_value(scene, "transition_out")
    is_flash = _token(explicit_out) == "FLASH"
    if not is_flash and not (current_mode == "full" and resolve_emotion(scene) in {"joy", "anger"}):
        return ""
    duration = resolve_duration_sec(scene)
    start = max(0.0, duration * 0.62)
    end = min(duration, start + 0.16)
    return f"eq=brightness=0.18:enable='between(t,{start:.3f},{end:.3f})'"


def build_scene_filter(
    scene: Any,
    total_frames: Optional[int] = None,
    base_filter: str = "",
    mode: Optional[str] = None,
) -> str:
    if not is_enabled():
        return ""
    current_mode = preset_mode() if mode is None else mode
    if current_mode == "off" or not has_vfx_metadata(scene):
        return ""
    filters = [build_color_grade(resolve_visual_medium(scene), resolve_emotion(scene), current_mode)]
    zoom = build_zoom_filter(scene, total_frames=total_frames, base_filter=base_filter, mode=current_mode)
    if zoom:
        filters.append(zoom)
    shake = build_impact_shake_filter(scene, current_mode)
    if shake:
        filters.append(shake)
    flash = build_flash_filter(scene, current_mode)
    if flash:
        filters.append(flash)
    return ",".join(filters[: 4 if current_mode == "full" else 3])


def _concat_plan(enabled: bool) -> Dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "mode": "concat",
        "filter_complex": None,
        "output_label": None,
        "transition_count": 0,
        "transitions": [],
        "preset_mode": preset_mode(),
        "max_transitions": max_transitions(),
    }


def _segment_scene(segment: Any) -> Any:
    if isinstance(segment, dict):
        return segment.get("scene")
    return getattr(segment, "scene", None)


def _segment_duration(segment: Any) -> float:
    value = segment.get("duration_sec") if isinstance(segment, dict) else getattr(segment, "duration_sec", None)
    try:
        duration = float(value)
    except (TypeError, ValueError):
        duration = DEFAULT_SCENE_DURATION
    return max(0.5, min(60.0, duration))


def build_video_plan(
    segments: List[Any],
    enabled: Optional[bool] = None,
    mode: Optional[str] = None,
    max_count: Optional[int] = None,
    seconds: Optional[float] = None,
) -> Dict[str, Any]:
    active = is_enabled() if enabled is None else bool(enabled)
    current_mode = preset_mode() if mode is None else mode
    if not active or current_mode == "off" or len(segments) < 2:
        return _concat_plan(active)

    cap = max_transitions() if max_count is None else max(0, min(16, int(max_count)))
    specs: List[Optional[Dict[str, Any]]] = []
    for index in range(len(segments) - 1):
        current_scene = _segment_scene(segments[index])
        next_scene = _segment_scene(segments[index + 1])
        if not has_vfx_metadata(current_scene) and not has_vfx_metadata(next_scene):
            specs.append(None)
            continue
        spec = transition_spec(current_scene, "out", seconds)
        if spec is not None and spec.get("type") == "cut":
            specs.append(None)
            continue
        if spec is None:
            spec = transition_spec(next_scene, "in", seconds)
            if spec is not None and spec.get("type") == "cut":
                spec = None
        specs.append(spec)

    candidates = [(index, spec) for index, spec in enumerate(specs) if spec is not None]
    candidates.sort(key=lambda item: (0 if item[1].get("explicit") else 1, item[0]))
    keep_indices = {index for index, _ in candidates[:cap]}
    for index, spec in enumerate(specs):
        if spec is None or index not in keep_indices:
            specs[index] = None
    if not keep_indices:
        return _concat_plan(active)

    durations = [_segment_duration(segment) for segment in segments]
    parts: List[str] = []
    for index in range(len(segments)):
        outgoing = specs[index] if index < len(specs) else None
        if outgoing:
            parts.append(
                f"[{index}:v]tpad=stop_mode=clone:stop_duration={outgoing['duration']:.3f}[v{index}]"
            )
        else:
            parts.append(f"[{index}:v]null[v{index}]")

    current_label = "[v0]"
    cumulative = durations[0]
    transitions: List[Dict[str, Any]] = []
    for index, spec in enumerate(specs):
        next_label = f"[v{index + 1}]"
        if spec is None:
            parts.append(f"{current_label}{next_label}concat=n=2:v=1:a=0[x{index}]")
        else:
            offset = max(0.0, cumulative - spec["duration"])
            parts.append(
                f"{current_label}{next_label}xfade=transition={spec['type']}:"
                f"duration={spec['duration']:.3f}:offset={offset:.3f}[x{index}]"
            )
            transitions.append(
                {
                    "from": index,
                    "to": index + 1,
                    "type": spec["type"],
                    "duration": spec["duration"],
                    "effect": spec.get("effect"),
                }
            )
        current_label = f"[x{index}]"
        cumulative += durations[index + 1]

    return {
        "enabled": True,
        "mode": "xfade",
        "filter_complex": ";".join(parts),
        "output_label": current_label,
        "transition_count": len(transitions),
        "transitions": transitions,
        "preset_mode": current_mode,
        "max_transitions": cap,
    }
