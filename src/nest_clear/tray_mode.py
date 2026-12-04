"""盘级模式的通用持久状态。film_mode 和 cone_depth_mode 待迁移。"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile


class TrayLockedMode:
    """开盘读取、一盘锁定的布尔模式开关（state/<name>.json + state/<name>.lock）。"""

    def __init__(self, name: str, label: str):
        self.name = name
        self.label = label

    def read(self, root) -> bool:
        path = Path(root) / 'state' / f'{self.name}.json'
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return False
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f'{self.label}状态文件无效') from exc
        if not isinstance(value, dict) or type(value.get('enabled')) is not bool:
            raise ValueError(f'{self.label}状态文件无效')
        return value['enabled']

    def write(self, root, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise ValueError('模式须为布尔值')
        path = Path(root) / 'state' / f'{self.name}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                             prefix=f'.{self.name}_', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({'enabled': enabled}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @contextmanager
    def lock(self, root):
        directory = Path(root) / 'state'
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f'{self.name}.lock').open('a+') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def start_tray(self, root) -> bool:
        with self.lock(root):
            return self.read(root)
