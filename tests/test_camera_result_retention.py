from itertools import count
import time
from types import SimpleNamespace

from autoweaver.motion_policy.blackboard import Blackboard
from autoweaver.motion_policy.nodes.node import Status
from autoweaver.motion_policy.world_board import WorldBoard
from autoweaver.worker.base import next_request_id
from autoweaver.worker.clock import BTClock
import numpy as np
import pytest

from nest_clear.flow.tool_offset import ToolOffset
from nest_clear.workers.camera import CameraWorker


class FrameSource:
    def __init__(self):
        self.frames = count(1)

    def snapshot(self):
        return np.full((4, 6, 3), next(self.frames), dtype=np.uint8)

    def close(self):
        pass


@pytest.fixture
def camera_clock():
    board = WorldBoard()
    clock = BTClock(board)
    clock.attach_worker(CameraWorker("mock", "retention", FrameSource()))
    try:
        yield board, clock
    finally:
        clock.shutdown()


def wait_for_capture(board, clock, request_id):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        tick = clock.tick_once()
        if request_id == board.read_state("camera.last_completed_id", 0):
            return tick
        time.sleep(.001)
    pytest.fail(f"Camera request {request_id} did not complete")


def test_camera_retains_only_the_four_latest_results(camera_clock):
    board, clock = camera_clock
    requests = []
    for value in range(1, 17):
        request_id = next_request_id()
        requests.append(request_id)
        board.pass_note("camera", "execute", {"__request_id__": request_id, "stage": "coarse"}, sender="test")
        wait_for_capture(board, clock, request_id)
        results = board.read_state("camera.results")
        assert set(results) == set(requests[-4:])
        assert results[request_id]["value"][0][0, 0, 0] == value
        assert board.read_state("camera.evicted_through") == (requests[-5] if value > 4 else 0)


def test_tool_offset_reads_each_capture_before_requesting_the_next(camera_clock, tmp_path):
    board, clock = camera_clock
    frames_per_shot = 8
    ctx = SimpleNamespace(
        board=board,
        config=SimpleNamespace(tool_offset={"triangulation": {"frames_per_shot": frames_per_shot}}),
        events=SimpleNamespace(directory=tmp_path),
    )
    blackboard = Blackboard()
    blackboard.set_initial("task_id", 90)
    blackboard.set_initial("tooloffset_session", {"triangulation_state": {"view_index": 1}})
    capture = ToolOffset(ctx)
    capture.set_blackboard(blackboard)
    capture.tri_attempts = []
    assert capture._capture_90_frames(None) == Status.RUNNING
    capture.status = Status.RUNNING

    for index in range(frames_per_shot):
        # Tick the call to send exactly one request, then let it publish while
        # the consumer waits with that result still unread.
        assert capture.tick(board.snapshot(), clock.tick_once()) == Status.RUNNING
        clock.tick_once()
        request_id = board.read_state("camera.last_request_id")
        tick = wait_for_capture(board, clock, request_id)
        assert not board.read_state("camera.pending_requests")
        assert len(capture.tri_frames) == index
        assert request_id in board.read_state("camera.results")
        assert capture.tick(board.snapshot(), tick) == Status.RUNNING
        assert len(capture.tri_frames) == index + 1

    assert capture.stage == "detect_triangulate"
    assert [int(image[0, 0, 0]) for image, _ in capture.tri_frames] == list(range(1, frames_per_shot + 1))
    assert len(board.read_state("camera.results")) == 4
