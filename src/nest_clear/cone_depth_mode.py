"""标定尖下针标定模式的持久状态（纯标准库，供主程序与系统 Python 界面共用）。"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile


def read_mode(root):
    path = Path(root) / 'state' / 'cone_depth_mode.json'
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return False
    if not isinstance(value, dict) or type(value.get('enabled')) is not bool:
        raise ValueError('标定尖下针标定模式状态文件无效')
    return value['enabled']


def write_mode(root, enabled):
    if type(enabled) is not bool:
        raise ValueError('模式须为布尔值')
    path = Path(root) / 'state' / 'cone_depth_mode.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=path.parent, prefix='.cone_depth_mode_', delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump({'enabled': enabled}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def may_change_mode(supervisor, main, active_session=False):
    """主程序未运行或空闲且无活动工具偏移/标定尖会话时允许切换。"""
    if not isinstance(supervisor, dict) or not supervisor.get('pid'):
        return False
    if supervisor.get('child_pid'):
        return not active_session and main.get('mode') == '空闲'
    return supervisor.get('child_state') not in ('启动中', '运行', '就绪')


@contextmanager
def mode_lock(root):
    directory = Path(root) / 'state'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'cone_depth_mode.lock').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def start_session(root):
    """与界面切换互斥，先登记活动会话再读取模式。"""
    with mode_lock(root):
        enabled = read_mode(root)
        (Path(root) / 'state' / 'cone_depth_session.pid').write_text(str(os.getpid()), encoding='ascii')
        return enabled


def session_active(root, child_pid):
    try:
        return int((Path(root) / 'state' / 'cone_depth_session.pid').read_text()) == int(child_pid)
    except (OSError, ValueError, TypeError):
        return False


def end_session(root):
    with mode_lock(root):
        (Path(root) / 'state' / 'cone_depth_session.pid').unlink(missing_ok=True)


def clear_stale_session(root):
    with mode_lock(root):
        path = Path(root) / 'state' / 'cone_depth_session.pid'
        try:
            owner = int(path.read_text(encoding='ascii'))
        except (OSError, ValueError):
            owner = None
        if owner != os.getpid():
            path.unlink(missing_ok=True)
