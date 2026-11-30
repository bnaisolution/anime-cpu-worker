import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN = ROOT / "main.py"
SOURCE = MAIN.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def function_source(name):
    node = next(item for item in TREE.body if isinstance(item, ast.FunctionDef) and item.name == name)
    return ast.get_source_segment(SOURCE, node)


def schema_fields(name):
    node = next(item for item in TREE.body if isinstance(item, ast.ClassDef) and item.name == name)
    fields = {}
    for statement in node.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            fields[statement.target.id] = statement.value is not None
    return fields


def test_main_imports_vfx_engine():
    assert "import vfx_engine" in SOURCE


def test_scene_schema_accepts_optional_vfx_fields():
    fields = schema_fields("SceneManifestItem")
    assert fields["emotion"] is True
    assert fields["visual_medium"] is True
    assert fields["transition_in"] is True
    assert fields["transition_out"] is True


def test_scene_filter_helper_preserves_yuv420p_last():
    helper = function_source("_with_vfx_scene_filter")
    assert "build_scene_filter" in helper
    assert 'suffix = ",format=yuv420p"' in helper


def test_render_episode_uses_xfade_only_when_active():
    render = function_source("render_episode")
    assert 'vfx_engine.build_video_plan' in render
    assert 'vfx_plan["mode"] == "xfade"' in render
    assert "video_for_final = vfx_vid" in render
    assert "video_for_final = concat_vid" in render
    assert '"-pix_fmt",' in render
    assert '"yuv420p",' in render


def test_render_episode_keeps_legacy_video_concat():
    render = function_source("render_episode")
    assert '"-f", "concat", "-safe", "0", "-i", vid_list_txt, "-c", "copy", concat_vid' in render
    assert '"-f", "concat", "-safe", "0", "-i", voice_list_txt, "-c", "copy", concat_voice' in render
    assert '"-f", "concat", "-safe", "0", "-i", sfx_list_txt, "-c", "copy", concat_sfx' in render


def test_health_and_response_expose_compact_vfx_summary():
    render = function_source("render_episode")
    health = function_source("health")
    assert '"vfx": {' in render
    assert '"transition_count"' in render
    assert '"vfx": vfx_engine.summary()' in health
