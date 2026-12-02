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
from test_tooloffset_flow import rig  # noqa: F401


class MemoryRegisters:
    def __init__(self):
        self.words = {}
        self.reads = []

    def read_u16(self, address):
        self.reads.append(address)
        return self.words.get(address, 0)

    def write_u16(self, address, value):
        self.words[address] = value

    def write_real32_block(self, address, values):
        words = [word for value in values for word in encode_real32(value)]
        self.words.update(enumerate(words, start=address))

    def request(self, task, func, raw_tool, calibration_tool):
        self.words.update({40904: func, 40905: raw_tool, 40906: calibration_tool, 40903: task})


@pytest.fixture
def registers(rig, monkeypatch):
    io = MemoryRegisters()
    contract = load_contract('config/plc_contract.yaml')
    worker = PlcWorker(Handshake(io, contract, events=rig.events))
    monkeypatch.setattr(rig.plc, 'execute', worker.execute)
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
    xyz = tuple(decode_real32([registers.words[a], registers.words[a + 1]]) for a in (40942, 40944, 40946))
    assert xyz == tuple(rig.cfg.camera_calibration['start_xyz'])
    session = rig.batch.blackboard.read('pickaccuracy_session')
    assert session['tool'] == 2 and session['phase'] == 'wait155'
    assert session['commands'] == []
    assert not session['engine'].simple
    for name in ('plc.jsonl', 'events.jsonl'):
        request = next(row for row in log_rows(rig, name) if row['event'] == 'request')
        assert request['plc_tool_id'] == raw_tool and request['pickacc_tool_id'] == 2


@pytest.mark.parametrize('func', [150, 155, 156])
@pytest.mark.parametrize('bad_tool', [0, 3])
def test_invalid_40906_replies_999_with_task_id(rig, registers, func, bad_tool):
    registers.request(1, func, 1, bad_tool)
    rig.until(lambda: registers.words.get(40933) == 1 and not rig.events.request_pending)
    assert registers.words[40934] == 999
    assert registers.words[40935] == 1
    reply = next(row for row in log_rows(rig, 'plc.jsonl') if row['event'] == 'reply')
    assert reply['what'] == f'PLC 40906={bad_tool} 非法，挑取精度标定要求 1 或 2'


def test_changed_40906_replies_999(rig, registers):
    registers.request(1, 150, 7, 1)
    rig.until(lambda: registers.words.get(40933) == 1 and not rig.events.request_pending)
    assert registers.words[40934] == 150
    registers.request(2, 155, 7, 2)
    rig.until(lambda: registers.words.get(40933) == 2 and not rig.events.request_pending)
    assert registers.words[40934] == 999
    state = rig.events.status.data['pickacc']
    assert state['tool'] == 1
    assert state['pickacc_tool_id'] == 2
    assert '40906 从 1 变为 2' in state['message']


@pytest.mark.parametrize('func', [1, 90, 100, 110, 130, 160])
def test_other_functions_do_not_read_40906(registers, rig, func):
    registers.request(1, func, 7, 2)
    rig.until(lambda: registers.words.get(40933) == 1 and not rig.events.request_pending)
    assert 40906 not in registers.reads
    if func in (90, 100, 110, 130):
        assert registers.words[40934] == 999
        assert registers.words[40935] == 7
        reply = next(row for row in log_rows(rig, 'plc.jsonl') if row['event'] == 'reply')
        assert '40905=7 非法' in reply['what']


def test_banner_is_neutral_and_hidden_during_pick_calibration():
    accuracy = {'existing': {'tool1': {}, 'tool2': {'legacy_z_calibrated': True}}}
    assert pickacc_z_banner_text('空闲', accuracy) == '提示：工具1 尚无挑取精度标定的下针 Z，主流程暂用 pick_depth_z'
    assert pickacc_z_banner_text('挑取精度标定中', accuracy) == ''
    assert pickacc_z_banner_text('挑毛中', {'existing': {'tool1': {'z_calibrated': True, 'legacy_z_calibrated': False}},
                                          'use_for_pick_z': True}) == ''


@pytest.mark.parametrize('rig', ['v4'], indirect=True)
def test_first_tool_v4_cycle_saves_without_existing_compensation(rig):
    rig.camera.angle = 0.0
    rig.camera.scale = 1.0
    rig.plc.actual = (V4_CENTER_XY_MM[0], V4_CENTER_XY_MM[1], -5.0)
    path = rig.root / 'calibration' / 'pick_compensation.yaml'
    assert not path.exists()
    rig.plc.request = (1, 150, 7, 1)
    state = rig.events.status.data['pickacc']
    rig.until(lambda: 1 in rig.plc.replies)
    task = 1
    rig.plc.actual = rig.plc.replies[task][1]['scan_xyz']
    for i in range(5):
        while True:
            task += 1
            code, coords = rig.request(task, 155, 5, pickacc_tool_id=1)
            if code == 155:
                break
            assert code == 150, state
            rig.plc.actual = coords['scan_xyz']
        x, y, z = coords['calibration1_xyz']
        assert z == -5.0
        rig.plc.actual = (x + 0.02, y - 0.01, -8.0)
        task += 1
        rig.plc.request = (task, 156, 7, 1)
        rig.until(lambda: state.get('phase') == 'tool_in_place')
        send(rig.root, 'pickacc_calculate')
        rig.until(lambda: task in rig.plc.replies or state.get('phase') == 'confirm')
        if i < 4:
            assert rig.plc.replies[task][0] == 156
            task += 1
            code, coords = rig.request(task, 150, 0, pickacc_tool_id=1)
            assert code == 150
            rig.plc.actual = coords['scan_xyz']
    assert state['phase'] == 'confirm'
    assert state['sheet'] == 'v4'
    assert state['measured_count'] == 5
    assert all(not s.get('camera_clamped') for s in state['samples'])
    send(rig.root, 'pickacc_confirm', {'accept': True})
    rig.until(lambda: task in rig.plc.replies)
    assert rig.plc.replies[task][0] == 151
    assert rig.plc.replies[task][1]['pc_tool_id'] == 7
    result = read(path)['tool1']
    assert result['sheet'] == 'v4'
    assert result['constant_xy'] == pytest.approx([0.02, -0.01])
    assert evaluate_z(result, V4_CENTER_XY_MM) == pytest.approx(-8.0 - load_config("config/nest_clear.yaml").pick_accuracy["paper_thickness_mm"])
