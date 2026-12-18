"""T230 归档字节、反压和退出排空。"""

from dataclasses import replace
import json
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np
import pytest

from nest_clear.config import ImagePushConfig
from nest_clear.display.push import ImagePublisher
from nest_clear.paths import live_image_file
from nest_clear.record.events import EventRecorder
from nest_clear.record.images import ImageArchive
from nest_clear.record.summary import TraySummary


@pytest.mark.parametrize(("image_format", "quality", "color", "live_encodes"), [
    ("png", 3, True, 0),
    ("jpg", 95, True, 0),
    ("jpg", 85, True, 1),
    ("png", 3, False, 1),
])
def test_archive_pixels_and_live_jpeg_parameters(tmp_path, monkeypatch, image_format, quality, color, live_encodes):
    events = EventRecorder(tmp_path, run=True)
    archive = ImageArchive(events, True, image_format, quality, 30)
    rng = np.random.default_rng(230)
    shape = (57, 84, 3) if color else (57, 84)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    raw_level = quality if image_format == "png" else 3
    raw_params = [cv2.IMWRITE_PNG_COMPRESSION, raw_level]
    if image_format == "png" and quality == 3 and color:
        raw_params.extend([cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE])
    raw_png = cv2.imencode(".png", image, raw_params)[1].tobytes()
    original = image.copy()
    overlay_bgr = image if color else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay_quality = quality if image_format == "jpg" else 95
    overlay_jpeg = cv2.imencode(".jpg", overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, overlay_quality])[1].tobytes()
    encode = cv2.imencode
    encoded = []

    def count_encode(*args):
        encoded.append(args[0])
        return encode(*args)

    monkeypatch.setattr(cv2, "imencode", count_encode)
    try:
        raw = archive.capture_raw(image, sequence=1, capture_id="c1", kind="fine",
                                  tray="0001", view=1, shot="f01", task_id=1)
        archive.rendered(image, 1, 1, raw, capture_id="c1")
        image[:] = 0
    finally:
        archive.close()
    assert (tmp_path / raw).read_bytes() == raw_png
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / raw), cv2.IMREAD_UNCHANGED), original)
    assert (tmp_path / raw.replace("_raw.png", "_ovl.jpg")).read_bytes() == overlay_jpeg
    assert live_image_file(tmp_path).read_bytes() == jpeg
    assert (events.run_directory / "live/latest.jpg").read_bytes() == jpeg
    assert encoded == [".jpg"] * live_encodes


def test_archive_backpressure_admits_and_drains_all_images(tmp_path, monkeypatch):
    events = EventRecorder(tmp_path, run=True)
    archive = ImageArchive(events, True, "png", 3, 30, queue_size=1,
                           wait_when_full=True, queue_wait_timeout_s=2.0)
    first_started, waiting_for_slot, release = Event(), Event(), Event()
    writer = archive._write
    acquire_slot = archive.slots.acquire

    def observe_acquire(*, blocking, timeout=None):
        if first_started.is_set():
            assert blocking
            assert timeout == 2.0
            waiting_for_slot.set()
        return acquire_slot(blocking=blocking, timeout=timeout)

    def held_write(path, image, targets):
        if not first_started.is_set():
            first_started.set()
            assert release.wait(3)
        writer(path, image, targets)

    monkeypatch.setattr(archive, "_write", held_write)
    monkeypatch.setattr(archive.slots, "acquire", observe_acquire)
    image = np.full((32, 32, 3), 42, np.uint8)
    first = archive.capture_raw(image, sequence=1, capture_id="c1", kind="coarse",
                                tray="0001", view=1, shot="c01", task_id=1)
    try:
        assert first_started.wait(2)
        archive.rendered_deferred(lambda: image, 1, 1, first, capture_id="c1")
        assert waiting_for_slot.wait(2)
    finally:
        release.set()
        archive.close()
    assert (tmp_path / first).exists()
    assert (tmp_path / first.replace("_raw.png", "_ovl.jpg")).exists()
    assert '"event": "image_dropped"' not in (events.run_directory / "events.jsonl").read_text()


def test_capture_raw_returns_after_queue_wait_timeout(tmp_path, monkeypatch, caplog):
    events = EventRecorder(tmp_path, run=True)
    timeout = 0.12
    archive = ImageArchive(events, True, "png", 3, 30, queue_size=1,
                           wait_when_full=True, queue_wait_timeout_s=timeout)
    first_started, release = Event(), Event()
    writer = archive._write

    def blocked_write(path, image, targets):
        first_started.set()
        assert release.wait(3)
        writer(path, image, targets)

    monkeypatch.setattr(archive, "_write", blocked_write)
    image = np.full((32, 32, 3), 42, np.uint8)
    capture_args = dict(kind="coarse", tray="0001", view=1)
    try:
        first = archive.capture_raw(image, sequence=1, capture_id="c1", shot="c01", task_id=1, **capture_args)
        assert first_started.wait(2)
        start = monotonic()
        second = archive.capture_raw(image, sequence=2, capture_id="c2", shot="c02", task_id=2, **capture_args)
        elapsed = monotonic() - start
        assert second is None
        assert timeout <= elapsed < timeout + 0.5
        assert not release.is_set()
    finally:
        release.set()
        archive.close()

    rows = [json.loads(line) for line in (events.run_directory / "events.jsonl").read_text().splitlines()]
    dropped, = (row for row in rows if row["event"] == "image_dropped")
    assert dropped["capture_id"] == "c2"
    assert dropped["reason"] == "queue_full_timeout"
    assert timeout * 1000 <= dropped["queue_wait_ms"] <= elapsed * 1000
    assert "queue_full_timeout" in caplog.text
    assert (tmp_path / first).exists()


def test_live_jpeg_falls_back_if_archive_write_fails(tmp_path, monkeypatch):
    events = EventRecorder(tmp_path, run=True)
    archive = ImageArchive(events, True, "png", 3, 30)
    image = np.full((32, 32, 3), 42, np.uint8)
    imwrite = cv2.imwrite

    def fail_overlay(path, *args):
        return False if path.endswith("_ovl.jpg") else imwrite(path, *args)

    monkeypatch.setattr(cv2, "imwrite", fail_overlay)
    try:
        raw = archive.capture_raw(image, sequence=1, capture_id="c1", kind="fine",
                                  tray="0001", view=1, shot="f01", task_id=1)
        archive.rendered(image, 1, 1, raw)
    finally:
        archive.close()
    assert (tmp_path / raw).exists()
    assert live_image_file(tmp_path).read_bytes() == cv2.imencode(".jpg", image)[1].tobytes()
    assert '"event": "image_dropped"' in (events.run_directory / "events.jsonl").read_text()


def test_close_drains_pending_ordinary_and_conclusion_frames(monkeypatch):
    entered, release = Event(), Event()
    sent = []

    def send(self, frame):
        entered.set()
        assert release.wait(2)
        sent.append(frame.title)

    monkeypatch.setattr(ImagePublisher, "_send", send)
    config = replace(ImagePushConfig(), enabled=True, source_ip="", url="http://127.0.0.1/upload")
    publisher = ImagePublisher(config)
    image = np.zeros((32, 32, 3), np.uint8)
    closer = Thread(target=publisher.close, kwargs={"drain_all": True})
    try:
        publisher.publish("main", image, title="inflight")
        assert entered.wait(2)
        publisher.publish("main", image, title="pending")
        publisher.publish("main", image, title="final", final=True)
        closer.start()
        with publisher._pending.ready:
            assert publisher._pending.ready.wait_for(lambda: publisher._pending.closed, timeout=1)
    finally:
        release.set()
        if closer.ident is not None:
            closer.join(3)
        publisher.close(timeout=0)
    assert sent == ["inflight", "pending", "final"]
    assert publisher.stats.dropped == 0


def test_tray_number_index_reads_appends_and_replaced_logs(tmp_path, monkeypatch):
    events = EventRecorder(tmp_path, run=True)
    event_file = events.run_directory / "events.jsonl"
    event_file.parent.mkdir(parents=True)
    summary = TraySummary(events)
    day = events.clock().date().isoformat()
    row = {"ts": f"{day}T12:00:00", "mono": 1}
    event_file.write_text(f'{{"tray_id": "{day}_0003"}}\n' * 5)
    summary.start(row)
    assert events.tray_id == f"{day}_0004"

    parse = summary._tray_number
    parsed = []

    def observe(line, date):
        if line:
            parsed.append(line)
        return parse(line, date)

    monkeypatch.setattr(summary, "_tray_number", observe)
    with event_file.open("a") as file:
        file.write(f'{{"tray_id": "{day}_0005"}}\n{{"tray_id": "{day}_0006"}}')
    summary.start(row)
    assert events.tray_id == f"{day}_0007"
    assert len(parsed) == 2

    with event_file.open("a") as file:
        file.write(f'\n{{"tray_id": "{day}_0009"}}\n')
    summary.start(row)
    assert events.tray_id == f"{day}_0010"

    replacement = event_file.with_suffix(".tmp")
    replacement.write_text(f'{{"tray_id": "{day}_0002"}}\n')
    replacement.replace(event_file)
    summary.start(row)
    assert events.tray_id == f"{day}_0003"
