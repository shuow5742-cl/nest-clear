"""挑取精度标定的独立工具寄存器、自动应答及首次保存。"""

import json

import pytest

from nest_clear.comm import Handshake, load_contract
from nest_clear.comm.codec import decode_real32, encode_real32
from nest_clear.config import load_config
from nest_clear.pickaccuracy.layout import V4_CENTER_XY_MM
from nest_clear.pickaccuracy.store import evaluate_z, read
from nest_clear.tooloffset.commands import send
from nest_clear.ui.model import pickacc_z_banner_text
from nest_clear.workers.plc import PlcWorker
from test_tooloffset_flow import pick_accuracy_rig as rig


class MemoryRegisters:
    def __init__(self):
        self.words = {}
        self.reads = []
        self.writes = []

    def read_u16(self, address):
        self.reads.append(address)
        return self.words.get(address, 0)

    def write_u16(self, address, value):
        self.writes.append(address)
        self.words[address] = value

    def write_real32_block(self, address, values):
        self.writes.append(address)
        words = [word for value in values for word in encode_real32(value)]
        self.words.update(enumerate(words, start=address))

    def request(self, task, func, raw_tool, calibration_tool):
        self.words.update({40904: func, 40905: raw_tool, 40906: calibration_tool, 40903: task})

    def xyz(self, address):
        return tuple(decode_real32([self.words[a], self.words[a + 1]]) for a in range(address, address + 6, 2))


@pytest.fixture
def registers(rig, monkeypatch):
    io = MemoryRegisters()
    contract = load_contract('config/plc_contract.yaml')
    worker = PlcWorker(Handshake(io, contract, events=rig.events))
    execute_simulated = rig.plc.execute

    def execute(payload):
        if payload['operation'] in ('request', 'reply'):
            return worker.execute(payload)
        return execute_simulated(payload)

    monkeypatch.setattr(rig.plc, 'execute', execute)
    return io


def log_rows(rig, name):
    path = rig.events.run_directory / name
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize('raw_tool', [0, 5, 7])
def test_first_150_automatically_replies_with_start_xyz(rig, registers, monkeypatch, raw_tool):
    sim_time = 0.0
    tick_once = rig.clock.tick_once

    def tick():
        nonlocal sim_time
        sim_time += .01
        tick_once()

    monkeypatch.setattr(rig.clock, 'tick_once', tick)
    rig.events.monotonic = lambda: sim_time
    registers.request(1, 150, raw_tool, 2)
    rig.until(lambda: registers.words.get(40933) == 1 and not rig.events.request_pending, timeout=1)
    assert sim_time < 1
    assert registers.words[40934] == 150
    assert registers.words[40935] == raw_tool
    assert registers.words[40936] == 2
    assert registers.writes == [40942, 40935, 40936, 40934, 40933]
    assert 40936 in registers.reads
    assert registers.xyz(40942) == tuple(rig.cfg.camera_calibration['start_xyz'])
    session = rig.batch.blackboard.read('pickaccuracy_session')
    assert session['tool'] == 2 and session['phase'] == 'wait155'
    assert session['commands'] == []
    assert not session['engine'].simple
    for name in ('plc.jsonl', 'events.jsonl'):
        request = next(row for row in log_rows(rig, name) if row['event'] == 'request')
        assert request['plc_tool_id'] == raw_tool and request['pickacc_tool_id'] == 2
    reply = next(row for row in log_rows(rig, 'plc.jsonl') if row['event'] == 'reply')
    assert (reply['pc_tool_id'], reply['pc_pickacc_tool_id'], reply['readback']) == (raw_tool, 2, 'ok')


@pytest.mark.parametrize('func', [150, 155, 156])
@pytest.mark.parametrize('bad_tool', [0, 3])
def test_invalid_40906_replies_999_with_task_id(rig, registers, func, bad_tool):
    registers.request(1, func, 1, bad_tool)
    rig.until(lambda: registers.words.get(40933) == 1 and not rig.events.request_pending)
    assert registers.words[40934] == 999
    assert registers.words[40935] == 1
    assert registers.words[40936] == bad_tool
    reply = next(row for row in log_rows(rig, 'plc.jsonl') if row['event'] == 'reply')
    assert reply['what'] == f'PLC 40906={bad_tool} 非法，挑取精度标定要求 1 或 2'


def test_changed_40906_replies_999(rig, registers):
    registers.request(1, 150, 7, 1)
    rig.until(lambda: registers.words.get(40933) == 1 and not rig.events.request_pending)
    assert registers.words[40934] == 150
    registers.request(2, 155, 7, 2)
    rig.until(lambda: registers.words.get(40933) == 2 and not rig.events.request_pending)
    assert registers.words[40934] == 999
    assert registers.words[40936] == 2
    state = rig.events.status.data['pickacc']
    assert state['tool'] == 1
    assert state['pickacc_tool_id'] == 2
    assert '40906 从 1 变为 2' in state['message']


@pytest.mark.parametrize('func', [151, 152, 153, 154])
def test_unknown_pickacc_request_still_echoes_40906(registers, rig, func):
    registers.request(1, func, 7, 65535)
    rig.until(lambda: registers.words.get(40933) == 1 and not rig.events.request_pending)
    assert registers.words[40934] == 999
    assert (registers.words[40935], registers.words[40936]) == (7, 65535)


@pytest.mark.parametrize('func', [1, 90, 100, 110, 130, 160])
def test_other_functions_do_not_read_40906_or_write_40936(registers, rig, func):
    registers.words[40936] = 321
    registers.request(1, func, 7, 2)
    rig.until(lambda: registers.words.get(40933) == 1 and not rig.events.request_pending)
    assert 40906 not in registers.reads
    assert 40936 not in registers.writes
    assert registers.words[40936] == 321
    if func in (90, 100, 110, 130):
        assert registers.words[40934] == 999
        assert registers.words[40935] == 7
        reply = next(row for row in log_rows(rig, 'plc.jsonl') if row['event'] == 'reply')
        assert '40905=7 非法' in reply['what']


@pytest.mark.parametrize('func', [1, 90, 150, 155, 156])
def test_startup_999_echoes_40906_only_for_pickacc(func):
    registers = MemoryRegisters()
    registers.request(12, func, 7, 3)
    worker = PlcWorker(Handshake(registers, load_contract('config/plc_contract.yaml')))
    assert worker.initialize() == 12
    expected = [] if func == 1 else [40935]
    if 150 <= func <= 156:
        expected.append(40936)
        assert registers.words[40936] == 3
    assert registers.writes == expected + [40934, 40933]
    assert (registers.words[40934], registers.words[40933]) == (999, 12)


@pytest.mark.parametrize('failure', ['invalid_payload', 'readback', 'readback_retry'])
def test_failure_reply_preserves_both_echoes(registers, rig, monkeypatch, failure):
    read = registers.read_u16
    write = registers.write_u16
    mismatch = failure != 'invalid_payload'
    interrupted = failure == 'readback_retry'

    def read_u16(address):
        nonlocal mismatch
        value = read(address)
        if address == 40936 and mismatch:
            mismatch = False
            return value + 1
        return value

    def write_u16(address, value):
        nonlocal interrupted
        if address == 40934 and value == 999 and interrupted:
            interrupted = False
            raise TimeoutError('应答写入中断')
        write(address, value)

    monkeypatch.setattr(registers, 'read_u16', read_u16)
    monkeypatch.setattr(registers, 'write_u16', write_u16)
    xyz = ['invalid', 2, 3] if failure == 'invalid_payload' else [1, 2, 3]
    payload = {'operation': 'reply', 'task_id': 1, 'func': 150,
               'coordinates': {'scan_xyz': xyz, 'pc_tool_id': 7, 'pc_pickacc_tool_id': 2}}
    if failure == 'readback_retry':
        with pytest.raises(TimeoutError):
            rig.plc.execute(payload)
        assert 40933 not in registers.words
    assert rig.plc.execute(payload) == 999
    assert (registers.words[40935], registers.words[40936], registers.words[40933]) == (7, 2, 1)
    assert registers.writes[-4:] == [40935, 40936, 40934, 40933]
    reply = next(row for row in log_rows(rig, 'plc.jsonl') if row['event'] == 'reply')
    assert (reply['pc_tool_id'], reply['pc_pickacc_tool_id']) == (7, 2)


def test_banner_is_neutral_and_hidden_during_pick_calibration():
    reason = '未做有效的挑取精度下针 Z 标定，请做挑取精度标定'
    accuracy = {'existing': {'tool1': {'chain_reason': reason}}}
    assert pickacc_z_banner_text('空闲', accuracy) == f'工具1：{reason}'
    assert pickacc_z_banner_text('挑取精度标定中', accuracy) == ''
    assert pickacc_z_banner_text('挑毛中', {'existing': {'tool1': {'z_calibrated': True, 'legacy_z_calibrated': False}},
                                          'use_for_pick_z': True}) == ''


@pytest.mark.parametrize('rig', ['v6'], indirect=True)
@pytest.mark.parametrize('tool,address', [(1, 40960), (2, 40966)])
def test_v6_155_writes_only_selected_pick_xyz(rig, registers, tool, address):
    rig.camera.angle = 0.
    rig.camera.scale = 1.
    preserved = {a: 1234 for a in range(40948, 40972) if not address <= a < address + 6}
    registers.words.update(preserved)
    registers.request(1, 150, 7, tool)
    rig.until(lambda: registers.words.get(40933) == 1 and not rig.events.request_pending)
    assert registers.words[40934] == 150
    rig.plc.actual = registers.xyz(40942)
    for task in range(2, 8):
        registers.writes.clear()
        registers.reads.clear()
        registers.request(task, 155, 7, tool)
        rig.until(lambda: registers.words.get(40933) == task and not rig.events.request_pending)
        if registers.words[40934] == 155:
            break
        assert registers.words[40934] == 150, rig.events.status.data['pickacc']
        rig.plc.actual = registers.xyz(40942)
    else:
        pytest.fail('未收到 155 应答')
    assert registers.writes == [address, 40935, 40936, 40934, 40933]
    assert set(range(address, address + 6)) <= set(registers.reads)
    assert (registers.words[40935], registers.words[40936]) == (7, tool)
    assert {a: registers.words[a] for a in preserved} == preserved
    engine = rig.batch.blackboard.read('pickaccuracy_session')['engine']
    x, y = engine.measured[engine.current]
    dx, dy = engine.offsets[tool - 1][:2]
    assert registers.xyz(address) == pytest.approx((x + dx, y + dy, -5.))


@pytest.mark.parametrize('rig', ['v4'], indirect=True)
@pytest.mark.parametrize('accept', [True, False])
def test_first_tool_v4_cycle_without_existing_compensation(rig, registers, accept):
    rig.camera.angle = 0.0
    rig.camera.scale = 1.0
    rig.plc.actual = (V4_CENTER_XY_MM[0], V4_CENTER_XY_MM[1], -5.0)
    path = rig.root / 'calibration' / 'pick_compensation.yaml'
    assert not path.exists()
    state = rig.events.status.data['pickacc']

    def send_request(task, func, raw_tool):
        registers.words[40936] = 321
        registers.request(task, func, raw_tool, 1)

    def replied(task):
        return registers.words.get(40933) == task and not rig.events.request_pending

    def wait_reply(task, raw_tool):
        rig.until(lambda: replied(task))
        assert (registers.words[40935], registers.words[40936]) == (raw_tool, 1)
        return registers.words[40934]

    task = 1
    send_request(task, 150, 7)
    assert wait_reply(task, 7) == 150
    rig.plc.actual = registers.xyz(40942)
    for i in range(5):
        while True:
            task += 1
            send_request(task, 155, 5)
            code = wait_reply(task, 5)
            if code == 155:
                break
            assert code == 150, state
            rig.plc.actual = registers.xyz(40942)
        x, y, z = registers.xyz(40960)
        assert z == -5.0
        rig.plc.actual = (x + 0.02, y - 0.01, -8.0)
        task += 1
        send_request(task, 156, 7)
        rig.until(lambda: state.get('phase') == 'tool_in_place')
        send(rig.root, 'pickacc_calculate')
        rig.until(lambda: replied(task) or state.get('phase') == 'confirm')
        if i < 4:
            assert wait_reply(task, 7) == 156
            task += 1
            send_request(task, 150, 0)
            assert wait_reply(task, 0) == 150
            rig.plc.actual = registers.xyz(40942)
    assert state['phase'] == 'confirm'
    assert state['sheet'] == 'v4'
    assert state['measured_count'] == 5
    assert all(not s.get('camera_clamped') for s in state['samples'])
    send(rig.root, 'pickacc_confirm', {'accept': accept})
    assert wait_reply(task, 7) == (151 if accept else 152)
    if not accept:
        assert not path.exists()
        return
    result = read(path)['tool1']
    assert result['sheet'] == 'v4'
    # PLC REAL32 坐标存在单精度舍入误差。
    assert result['constant_xy'] == pytest.approx([0.02, -0.01], abs=1e-5)
    assert evaluate_z(result, V4_CENTER_XY_MM) == pytest.approx(-8.0 - load_config("config/nest_clear.yaml").pick_accuracy["paper_thickness_mm"])
