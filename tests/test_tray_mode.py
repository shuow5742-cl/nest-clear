import fcntl
import json

import pytest

from nest_clear.tray_mode import TrayLockedMode


def test_missing_file_defaults_to_off_and_writes_booleans(tmp_path):
    mode = TrayLockedMode("example", "示例模式")
    path = tmp_path / "state" / "example.json"
    assert mode.read(tmp_path) is False
    assert mode.start_tray(tmp_path) is False
    assert not path.exists()

    for enabled in (True, False):
        mode.write(tmp_path, enabled)
        assert mode.read(tmp_path) is enabled
        assert json.loads(path.read_text()) == {"enabled": enabled}

    with pytest.raises(ValueError, match="布尔"):
        mode.write(tmp_path, 1)
    assert mode.read(tmp_path) is False


@pytest.mark.parametrize("content", [b"{", b'{"enabled": 1}', b"[]", b"{}", b"\xff"])
def test_invalid_state_file_names_the_mode(tmp_path, content):
    mode = TrayLockedMode("example", "示例模式")
    mode.write(tmp_path, True)
    (tmp_path / "state" / "example.json").write_bytes(content)
    with pytest.raises(ValueError, match="示例模式状态文件无效"):
        mode.start_tray(tmp_path)


def test_start_tray_reads_under_exclusive_lock_and_releases_on_error(tmp_path, monkeypatch):
    mode = TrayLockedMode("example", "示例模式")
    mode.write(tmp_path, True)
    original_read = mode.read
    path = tmp_path / "state" / "example.lock"

    def read_under_lock(root):
        with path.open("a+") as contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return original_read(root)

    monkeypatch.setattr(mode, "read", read_under_lock)
    assert mode.start_tray(tmp_path) is True
    (tmp_path / "state" / "example.json").write_text("invalid")
    with pytest.raises(ValueError):
        mode.start_tray(tmp_path)
    with path.open("a+") as contender:
        fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
