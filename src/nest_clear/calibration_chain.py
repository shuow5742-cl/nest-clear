"""标定产物间的依赖关系及 PLC 门禁。"""

from dataclasses import dataclass, replace
from hashlib import sha256
import math
from pathlib import Path
from uuid import uuid4

import yaml

from nest_clear.guard import GuardError
from nest_clear.pickaccuracy import store as pick_store
from nest_clear.tooltip.core import ToolTipBaseline, compute_compensation
from nest_clear.tooltip.store import load_baseline, load_tools
from nest_clear.tooloffset.store import _read as read_tool_offsets, offset_xy
from nest_clear.vision.geometry import load_calibration


PICK_REFERENCES = ('camera_calibration_sha256', 'tool_offset_lineage_id', 'baseline_chain_id')
_READ_ERRORS = (GuardError, OSError, ValueError, OverflowError, yaml.YAMLError)


def camera_digest(path):
    """读取有效、非占位的主相机标定及其内容指纹。"""
    path = Path(path)
    before = path.read_bytes()
    if load_calibration(path, warn_placeholder=False).placeholder:
        raise GuardError('CALIBRATION-PLACEHOLDER', '相机标定为占位，未标定', '标定链', '请做相机标定')
    if before != path.read_bytes():
        raise GuardError('CALIBRATION-CHANGED', '相机标定文件正在更新', '标定链', '请在相机标定完成后重试')
    return sha256(before).hexdigest()


def require_loaded_camera(events, digest, where):
    """阻止运行中的相机模型与本次标定文件指纹脱节。"""
    if getattr(events, 'camera_calibration_sha256', digest) != digest:
        raise _blocked('相机标定文件与已加载模型不一致，请重新初始化以加载相机标定', where)


def lineage_id(entry):
    """判定 90 结果本身是否可用，允许相机版本与当前不同以进行复测。"""
    if not isinstance(entry, dict) or entry.get('pending_tools_write'):
        return None
    lineage = entry.get('lineage_id')
    digest = entry.get('camera_calibration_sha256')
    if not isinstance(lineage, str) or not lineage.strip():
        return None
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        return None
    try:
        offset_xy(entry)
    except (ValueError, OverflowError):
        return None
    return lineage


@dataclass(frozen=True)
class ToolChain:
    tool: int
    camera_sha: str | None
    offset_lineage: str | None
    baseline: ToolTipBaseline | None
    offset_xyz: tuple | None
    camera_reason: str | None
    tools_reason: str | None
    offset_reason: str | None
    baseline_reason: str | None
    pick_reason: str | None
    offset_result: dict | None
    pick_result: dict | None

    @property
    def references(self):
        return dict(zip(PICK_REFERENCES, (
            self.camera_sha, self.offset_lineage, self.baseline.baseline_chain_id if self.baseline else None,
        )))

    @property
    def first_issue(self):
        return self.camera_reason or self.tools_reason or self.offset_reason or self.baseline_reason or self.pick_reason

    @property
    def message(self):
        return f'工具{self.tool}：{self.first_issue or "标定链有效"}'

    def require(self, step, where):
        if step == 'change':
            reason = '；'.join(part for part in (self.baseline_reason, self.tools_reason) if part)
        else:
            reason = self.camera_reason or self.tools_reason or self.offset_reason
            if step == 'baseline':
                reason = reason or self.baseline_reason
        if reason:
            raise _blocked(f'工具{self.tool}：{reason}', where)


def _blocked(reason, where):
    return GuardError('CALIBRATION-CHAIN', reason, where, '按标定链提示完成对应标定后重试。')


def _read_artifact(reader, path):
    try:
        return reader(path), None
    except _READ_ERRORS as exc:
        return {}, exc.what if isinstance(exc, GuardError) else str(exc)


def pick_matches(entry, references):
    return isinstance(entry, dict) and all(value and entry.get(key) == value for key, value in references.items())


def selected_pick_z(entry, references, use_for_pick_z):
    """只采用与本链匹配的已标定 Z，包括切换新版标定时保留的 Z。"""
    if not pick_matches(entry, references):
        return None
    selected = pick_store.pick_z_entry(entry, use_for_pick_z)
    return selected if pick_matches(selected, references) else None


def _pick_reason(entry, references, use_for_pick_z):
    if not entry:
        return '未做挑取精度标定，请做挑取精度标定'
    if not pick_matches(entry, references):
        return '挑取精度标定已失效，需重做挑取精度标定'
    selected = selected_pick_z(entry, references, use_for_pick_z)
    if not pick_store.has_calibrated_z(selected):
        return '未做有效的挑取精度下针 Z 标定，请做挑取精度标定'
    try:
        pick_store.evaluate(entry, (0., 0.))
        pick_store.resolve_pick_z(selected, (0., 0.), 0.)
    except (GuardError, KeyError, TypeError, ValueError, OverflowError, IndexError, RuntimeError) as exc:
        return f'挑取精度标定结果无效，请重做挑取精度标定（{exc}）'
    return None


def inspect(config, calibration_path=None):
    """读取两把工具的状态。基准与 90 谱系绑定，独立于主相机版本。"""
    directory = Path(config.tool_calibration.directory)
    camera, camera_error = _read_artifact(camera_digest, calibration_path or config.vision.calibration)
    camera_reason = f'相机标定不可用，请做相机标定（{camera_error}）' if camera_error is not None else None
    offsets, offset_error = _read_artifact(read_tool_offsets, directory / 'tool_offset.yaml')
    tools, tools_error = _read_artifact(load_tools, directory / 'tools.yaml')
    picks, pick_error = _read_artifact(pick_store.read, directory / 'pick_compensation.yaml')
    states = {}
    for tool in (1, 2):
        key = f'tool{tool}'
        item = tools.get('tools', {}).get(key)
        tools_reason = None
        if tools_error is not None:
            tools_reason = f'tools.yaml 读取失败或无效，请检查当前工具偏移（{tools_error}）'
        elif item['source'] == '占位，未标定':
            tools_reason = '当前工具偏移为占位，需重做工具偏移标定'
        entry = offsets.get(key)
        lineage = lineage_id(entry) if item and not tools_reason else None
        if offset_error is not None:
            offset_reason = f'工具偏移标定结果无效，需重做工具偏移标定（{offset_error}）'
        elif not lineage:
            offset_reason = '缺少有效工具偏移标定，需重做工具偏移标定'
        elif camera_reason:
            offset_reason = '主相机标定不可用，无法核查工具偏移标定'
        elif entry['camera_calibration_sha256'] != camera:
            offset_reason = '相机标定已更新，需重做工具偏移标定'
        else:
            offset_reason = None
        baseline, baseline_error = _read_artifact(load_baseline, directory / f'{key}_baseline.yaml')
        baseline_reason = None
        if (baseline_error is not None or baseline.tool_name != key or
                {view.name for view in baseline.views} != {'front', 'side'} or
                not lineage or baseline.tool_offset_lineage_id != lineage or not baseline.baseline_chain_id):
            baseline_reason = '缺少有效对刀基准，需重做对刀基准'
            baseline = None
        references = dict(zip(PICK_REFERENCES, (
            camera if not camera_reason else None, lineage, baseline.baseline_chain_id if baseline else None,
        )))
        pick_reason = (f'挑取精度标定结果无效，请重做挑取精度标定（{pick_error}）' if pick_error is not None
                       else _pick_reason(picks.get(key), references, getattr(config, 'pick_accuracy', {}).get('use_for_pick_z', False)))
        states[tool] = ToolChain(tool, references[PICK_REFERENCES[0]], lineage, baseline,
                                 tuple(item['offset_xyz']) if item else None, camera_reason, tools_reason,
                                 offset_reason, baseline_reason, pick_reason,
                                 entry if isinstance(entry, dict) else None,
                                 picks.get(key) if isinstance(picks.get(key), dict) else None)
    return states


def prepare_baseline(config, calibration_path, tool, position):
    state = inspect(config, calibration_path)[tool]
    state.require('offset', '建立对刀基准')
    if state.baseline is None:
        chain_id = uuid4().hex
    else:
        implied = compute_compensation(state.baseline, position).offset_xyz
        if math.dist(implied, state.offset_xyz) > config.calibration_chain.tool_change_tol_mm:
            raise _blocked(f'工具{tool}：检测到换针后未做换针对刀（或工具偏移标定），请先做换针对刀再建立基准',
                           '建立对刀基准')
        chain_id = state.baseline.baseline_chain_id
    return state.offset_xyz, state.offset_lineage, chain_id


def publish(events, states):
    events.emit('calibration_chain_state', tools={
        f'tool{tool}': dict(message=state.message, ok=state.first_issue is None,
                            camera=state.camera_reason, tools=state.tools_reason, tool_offset=state.offset_reason,
                            baseline=state.baseline_reason, pick_accuracy=state.pick_reason)
        for tool, state in states.items()
    })


def refresh(events, config, calibration_path=None):
    publish(events, inspect(config, calibration_path))


def require_tray(events, config, calibration_path, task_id):
    states = inspect(config, calibration_path)
    if all(state.first_issue is None for state in states.values()):
        try:
            require_loaded_camera(events, states[1].camera_sha, '主流程／菲林测试开盘')
        except GuardError as exc:
            states = {tool: replace(state, camera_reason=exc.what) for tool, state in states.items()}
    publish(events, states)
    issues = [state.message for state in states.values() if state.first_issue]
    if issues:
        reason = '；'.join(issues)
        events.emit('warning', task_id=task_id, reason=reason)
        raise _blocked(reason, '主流程／菲林测试开盘')
    return states
