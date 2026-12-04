from pathlib import Path


def test_gui_launch_batch_exists_and_sets_gpu_affinity():
    batch_path = Path(__file__).resolve().parent.parent / "gui_launch.bat"
    content = batch_path.read_text(encoding="utf-8")

    assert batch_path.exists()
    assert "CUDA_VISIBLE_DEVICES" in content
    assert "JCODER_EMBED_DEVICE=cuda:0" in content
    assert "--harness" in content
    assert "-m gui.app" in content


def _launcher() -> str:
    return (Path(__file__).resolve().parent.parent / "gui_launch.bat").read_text(encoding="ascii")


def test_gpu_probe_redirect_is_not_caret_escaped_inside_quotes():
    # Inside a double-quoted string cmd keeps the caret, so PowerShell saw
    # `2^>$null`, sent stdout to $null, and the probe always came back empty:
    # the launcher silently used its hardcoded default GPU every time.
    content = _launcher()
    assert "2^>$null" not in content
    assert "2>$null" in content


def test_no_gpu_is_hidden_when_the_probe_finds_nothing():
    content = _launcher()
    assert "DEFAULT_GPU" not in content            # no hardcoded card index
    assert "if not defined GPU_INDEX goto no_gpu" in content
    before_label = content.split(":no_gpu")[0]
    assert 'set "CUDA_VISIBLE_DEVICES=%GPU_INDEX%"' in before_label


def test_user_chosen_embed_device_is_respected_and_start_is_preflighted():
    content = _launcher()
    assert 'if not defined JCODER_EMBED_DEVICE set "JCODER_EMBED_DEVICE=cuda:0"' in content
    preflight = content.index("import tkinter, click, rich, yaml, httpx")
    assert preflight < content.index('start "" "%PYTHONW_EXE%" -m gui.app')
    assert "\r\n" in (Path(__file__).resolve().parent.parent / "gui_launch.bat").read_bytes().decode("ascii")


def test_old_launcher_name_delegates():
    old = (Path(__file__).resolve().parent.parent / "launch_gui.bat").read_text(encoding="ascii")
    assert 'call "%~dp0gui_launch.bat" %*' in old
    assert "activate.bat" not in old
