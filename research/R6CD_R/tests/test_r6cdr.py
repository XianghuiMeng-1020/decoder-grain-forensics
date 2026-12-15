from pathlib import Path

from r6cdr.aom import command_for


def test_command_uses_registered_flags():
    command = command_for(Path("/tmp/rebuilt/aomenc"), Path("in.y4m"), Path("out.ivf"), 1920, 1080, 8)
    assert "--denoise-noise-level=8" in command
    assert "--cq-level=28" in command
    assert "--cpu-used=6" in command
    assert "--row-mt=0" in command
    assert "3.15.3" not in " ".join(command)


def test_system_encoder_is_refused():
    try:
        command_for(Path("/opt/homebrew/bin/aomenc"), Path("in.y4m"), Path("out.ivf"), 1280, 720, 0)
    except RuntimeError as exc:
        assert "refusing" in str(exc)
    else:
        raise AssertionError("system aomenc was accepted")
