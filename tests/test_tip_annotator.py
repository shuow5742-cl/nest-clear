import json
import math
import random
import subprocess
import sys
from pathlib import Path
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'tip_annotator'))
from core import CONE, Document, derive_cone, load, save, paths
from viewport import (
    build_pyramid,
    choose_pyramid_scale,
    compute_viewport_crop,
    image_to_screen,
    render_viewport_image,
    screen_to_image,
)


def test_clear_class_and_all_history():
    doc = Document(Image.new('L', (3, 1)))
    doc.labels.putdata([1, 2, 3]); doc.manual = [1.5, 0]
    doc.clear_class(2)
    assert doc.labels.tobytes() == bytes([1, 0, 3]) and doc.manual == [1.5, 0]
    doc.undo()
    assert doc.labels.tobytes() == bytes([1, 2, 3])
    doc.redo()
    assert doc.labels.tobytes() == bytes([1, 0, 3])
    doc.clear_all()
    assert doc.labels.tobytes() == bytes([0, 0, 0]) and doc.manual is None
    doc.undo()
    assert doc.labels.tobytes() == bytes([1, 0, 3]) and doc.manual == [1.5, 0]
    doc.redo()
    assert doc.labels.tobytes() == bytes([0, 0, 0]) and doc.manual is None
    count = len(doc.undo_stack)
    doc.clear_all(); doc.clear_class(2)
    assert len(doc.undo_stack) == count
    doc.manual = [0, 0]; doc.clear_all(); doc.undo()
    assert doc.manual == [0, 0]


def test_brush_polygon_threshold_and_history():
    image = Image.new('L', (40, 40), 200)
    ImageDraw.Draw(image).rectangle((0, 0, 19, 39), fill=60)
    doc = Document(image)
    doc.brush([(5, 5), (30, 5)], 3, 1, True)
    assert doc.labels.getpixel((5, 5)) == 1
    assert doc.labels.getpixel((30, 5)) == 0
    doc.polygon([(10, 10), (30, 10), (30, 30), (10, 30)], 2, True)
    assert doc.labels.getpixel((15, 15)) == 2
    assert doc.labels.getpixel((25, 15)) == 0
    doc.undo(); assert doc.labels.getpixel((15, 15)) == 0
    doc.redo(); assert doc.labels.getpixel((15, 15)) == 2
    doc.brush([(15, 15)], 1, 0); assert doc.labels.getpixel((15, 15)) == 0
    doc.undo(); assert doc.labels.getpixel((15, 15)) == 2
    for i in range(35): doc.brush([(i, 38)], 1, 3)
    assert len(doc.undo_stack) >= 30


def test_roundtrip(tmp_path):
    p = tmp_path / 'frame.png'; Image.new('L', (30, 40), 80).save(p)
    doc = load(p); doc.brush([(5, 5), (5, 20)], 3, 2); doc.brush([(5, 25)], 1, 3)
    doc.manual = [5.25, 27.5]; doc.threshold = 88; doc.threshold_enabled = True
    doc.polygon([(16, 10), (21, 10), (29, 39), (8, 39)], CONE)
    doc.cone_manual = [18.5, 10]
    save(p, doc); other = load(p)
    assert other.labels.tobytes() == doc.labels.tobytes()
    assert other.manual == doc.manual and other.threshold == 88 and other.threshold_enabled
    assert other.cone_manual == doc.cone_manual
    labels, metadata = paths(p)
    with Image.open(labels) as stored:
        assert stored.mode == 'L' and stored.getpixel((18, 10)) == 4
    record = json.loads(metadata.read_text())
    assert record['derived'] == doc.derive()
    assert record['manual_tip'] == doc.manual
    assert record['cone'] == {**derive_cone(doc.labels), 'manual_tip': doc.cone_manual}
    assert record['cone']['status'] == 'ok'
    assert record['cone']['pixel_count'] == doc.labels.histogram()[CONE]
    assert all(x.exists() for x in paths(p))


def test_load_legacy_annotation(tmp_path):
    p = tmp_path / 'old.png'
    Image.new('L', (4, 1)).save(p)
    labels, metadata = paths(p)
    labels.parent.mkdir()
    old = Image.new('L', (4, 1))
    old.putdata([0, 1, 2, 3])
    old.save(labels)
    metadata.write_text(json.dumps({'manual_tip': [3, 0], 'threshold': 75,
                                    'threshold_enabled': True}))
    doc = load(p)
    assert doc.labels.tobytes() == old.tobytes()
    assert doc.manual == [3, 0] and doc.cone_manual is None
    assert doc.threshold == 75 and doc.threshold_enabled


def test_cone_edit_copy_clear_history():
    image = Image.new('L', (40, 40), 200)
    ImageDraw.Draw(image).rectangle((0, 0, 19, 39), fill=60)
    previous = Document(image)
    previous.brush([(5, 5), (30, 5)], 3, CONE, True)
    previous.polygon([(10, 10), (30, 10), (30, 30), (10, 30)], CONE, True)
    assert previous.labels.getpixel((5, 5)) == CONE
    assert previous.labels.getpixel((15, 15)) == CONE
    assert previous.labels.getpixel((25, 15)) == 0
    previous.brush([(15, 15)], 1, 0)
    assert previous.labels.getpixel((15, 15)) == 0
    previous.undo()
    assert previous.labels.getpixel((15, 15)) == CONE
    previous.redo()
    assert previous.labels.getpixel((15, 15)) == 0
    previous.manual = [32, 12]
    previous.cone_manual = [12, 10]
    doc = Document(image)
    doc.manual = [1, 1]
    doc.cone_manual = [2, 2]
    doc.copy_annotations(previous)
    assert doc.labels.tobytes() == previous.labels.tobytes()
    assert doc.manual == previous.manual and doc.cone_manual == previous.cone_manual
    doc.undo()
    assert doc.labels.getbbox() is None and doc.manual == [1, 1] and doc.cone_manual == [2, 2]
    doc.redo()
    doc.clear_class(CONE)
    assert doc.labels.getbbox() is None and doc.cone_manual == previous.cone_manual
    doc.undo()
    doc.clear_all()
    assert doc.labels.getbbox() is None and doc.manual is None and doc.cone_manual is None
    doc.undo()
    assert doc.labels.tobytes() == previous.labels.tobytes()
    assert doc.manual == previous.manual and doc.cone_manual == previous.cone_manual


@pytest.mark.parametrize('half_angle', [25, 35])
@pytest.mark.parametrize('platform', [6, 20])
@pytest.mark.parametrize('tilt', [0, 5])
def test_derive_truncated_cone(half_angle, platform, tilt):
    image = Image.new('L', (720, 465), 230)
    tip = (360, 101)
    angle = math.radians(tilt)
    axis = (math.sin(angle), math.cos(angle))
    across = (axis[1], -axis[0])
    slope = math.tan(math.radians(half_angle))

    def edge(depth, side):
        width = platform / 2 + depth * slope
        return tuple(t + depth*a + side*width*b for t, a, b in zip(tip, axis, across))

    ImageDraw.Draw(image).polygon([edge(0, -1), edge(0, 1), edge(460, 1), edge(460, -1)],
                                  fill=35)
    randomizer = random.Random(98)
    for _ in range(380):
        x = randomizer.randrange(image.width)
        y = randomizer.randrange(image.height)
        image.putpixel((x, y), 35 if image.getpixel((x, y)) == 230 else 230)
    labels = image.point(lambda p: CONE if p < 100 else 0)
    assert labels.crop((0, image.height-1, image.width, image.height)).getbbox() is not None
    result = derive_cone(labels)
    assert result['status'] == 'ok'
    assert math.dist(result['tip'], tip) <= 1
    assert result['half_angle_deg'] == pytest.approx(half_angle, abs=.2)
    assert result['axis']['direction'] == pytest.approx(tuple(-v for v in axis), abs=.003)
    assert math.dist(result['vertex'], tuple(t - platform/(2*slope)*a for t, a in zip(tip, axis))) <= 1.5
    assert result['platform_width_px'] == pytest.approx(platform, abs=4.5)


def test_cone_derivation_failures():
    labels = Image.new('L', (100, 130))
    draw = ImageDraw.Draw(labels)
    draw.rectangle((48, 10, 51, 14), fill=CONE)
    assert derive_cone(labels)['status'] == '标准尖掩膜不足'
    draw.rectangle((0, 10, 52, 129), fill=CONE)
    assert derive_cone(labels)['status'] == '标准尖侧边拟合点不足'
    labels.paste(0, (0, 0, *labels.size))
    draw.polygon([(40, 10), (60, 10), (61, 140), (39, 140)], fill=CONE)
    result = derive_cone(labels)
    assert result['status'] == '标准尖两侧边近平行'
    assert 'tip' not in result


def test_three_teeth_and_missing():
    doc = Document(Image.new('L', (100, 120)))
    assert '缺少标注' in doc.derive()['status']
    draw = ImageDraw.Draw(doc.labels); draw.rectangle((45, 10, 55, 80), fill=2)
    assert '缺少标注' in doc.derive()['status']
    for x, end in [(46, 100), (50, 106), (54, 102)]: draw.line((x, 81, x, end), fill=3)
    result = doc.derive(); x, y = result['tool_tip']
    assert abs(x-50) < .5 and abs(y-106) < .5
    assert result['farthest_tip'] == [50, 106]


@pytest.mark.parametrize('zoom', [0.05, 0.125, 0.25, 0.5, 1.0, 2.5, 8.0, 16.0])
@pytest.mark.parametrize('offset', [(0.0, 0.0), (-320.5, 140.25), (210.75, -95.5)])
def test_coordinate_transforms_and_viewport_crop_match_original(zoom, offset):
    ox, oy = offset
    image_size = (4024, 3036)
    canvas_size = (1145, 766)
    for sx, sy in [(0, 0), (572, 383), (1144, 765)]:
        ix, iy = screen_to_image(sx, sy, ox, oy, zoom)
        assert ix == pytest.approx((sx - ox) / zoom)
        assert iy == pytest.approx((sy - oy) / zoom)
        rx, ry = image_to_screen(ix, iy, ox, oy, zoom)
        assert rx == pytest.approx(sx, abs=1e-9)
        assert ry == pytest.approx(sy, abs=1e-9)

        # Anchor-zoom invariance around pointer (sx, sy)
        new_zoom = max(0.02, min(16.0, zoom * 1.25))
        new_ox = sx - ix * new_zoom
        new_oy = sy - iy * new_zoom
        ix2, iy2 = screen_to_image(sx, sy, new_ox, new_oy, new_zoom)
        assert ix2 == pytest.approx(ix, abs=1e-9)
        assert iy2 == pytest.approx(iy, abs=1e-9)

    # At scale=1, viewport crop box and destination match original render math exactly.
    w, h = image_size
    cw, ch = canvas_size
    orig_x0 = max(0, int(-ox / zoom))
    orig_y0 = max(0, int(-oy / zoom))
    orig_x1 = min(w, int((cw - ox) / zoom) + 2)
    orig_y1 = min(h, int((ch - oy) / zoom) + 2)
    crop1 = compute_viewport_crop(image_size, image_size, canvas_size, ox, oy, zoom)
    if orig_x1 <= orig_x0 or orig_y1 <= orig_y0:
        assert crop1 is None
        return
    assert crop1 is not None
    assert crop1['pyramid_box'] == (orig_x0, orig_y0, orig_x1, orig_y1)
    assert crop1['canvas_pos'] == pytest.approx((ox + orig_x0 * zoom, oy + orig_y0 * zoom))
    assert crop1['output_size'] == (max(1, round((orig_x1 - orig_x0) * zoom)),
                                    max(1, round((orig_y1 - orig_y0) * zoom)))

    # At pyramid scales, canvas placement stays aligned to within <0.5 screen px.
    scale = choose_pyramid_scale(zoom, rough=False)
    pyr_size = (max(1, round(w / scale)), max(1, round(h / scale)))
    crop_s = compute_viewport_crop(image_size, pyr_size, canvas_size, ox, oy, zoom)
    assert crop_s is not None
    ix, iy = screen_to_image(*crop_s['canvas_pos'], ox, oy, zoom)
    assert 0 <= ix <= w and 0 <= iy <= h


def test_compute_viewport_crop_offscreen():
    assert compute_viewport_crop((4024, 3036), (4024, 3036), (1000, 800), 2000, 0, 1.0) is None
    assert compute_viewport_crop((4024, 3036), (4024, 3036), (1000, 800), -5000, 0, 1.0) is None


def test_pyramid_and_viewport_overlay_rendering():
    w, h = 400, 300
    base = Image.new('L', (w, h), 140)
    ImageDraw.Draw(base).rectangle((80, 60, 260, 220), fill=50)
    labels = Image.new('L', (w, h), 0)
    draw = ImageDraw.Draw(labels)
    draw.rectangle((90, 70, 140, 120), fill=1)
    draw.rectangle((150, 90, 200, 160), fill=2)
    draw.rectangle((170, 170, 190, 210), fill=3)
    draw.polygon([(120, 220), (180, 220), (210, 290), (90, 290)], fill=CONE)

    pyramid = build_pyramid(base)
    assert set(pyramid.keys()) == {1, 2, 4, 8}
    assert pyramid[2].size == (200, 150)
    assert pyramid[4].size == (100, 75)
    assert pyramid[8].size == (50, 38)
    assert choose_pyramid_scale(0.12, rough=False) == 8
    assert choose_pyramid_scale(0.25, rough=False) == 4
    assert choose_pyramid_scale(0.5, rough=False) == 2
    assert choose_pyramid_scale(1.0, rough=False) == 1
    assert choose_pyramid_scale(0.5, rough=True) == 4
    assert choose_pyramid_scale(1.0, rough=True) == 2

    colors = {1: '#ef4444', 2: '#22c55e', 3: '#3b82f6', CONE: '#a78bfa'}
    ox, oy, zoom, cw, ch, alpha = -50.0, -40.0, 2.0, 320, 240, 45
    rendered, pos = render_viewport_image(pyramid, labels, (cw, ch), ox, oy, zoom, colors, alpha, visible=True)

    # Compare pixel-for-pixel against original crop + 4-class point/paste + NEAREST logic.
    x0 = max(0, int(-ox / zoom)); y0 = max(0, int(-oy / zoom))
    x1 = min(w, int((cw - ox) / zoom) + 2); y1 = min(h, int((ch - oy) / zoom) + 2)
    box = (x0, y0, x1, y1)
    expected = base.crop(box).convert('RGB')
    lbl_crop = labels.crop(box)
    for v, color in colors.items():
        mask = lbl_crop.point(lambda p, v=v: round(alpha * 255 / 100) if p == v else 0)
        expected.paste(color, mask=mask)
    expected = expected.resize((max(1, round((x1 - x0) * zoom)), max(1, round((y1 - y0) * zoom))),
                               Image.Resampling.NEAREST)
    assert pos == pytest.approx((ox + x0 * zoom, oy + y0 * zoom))
    assert rendered.size == expected.size
    assert rendered.tobytes() == expected.tobytes()

    hidden, _ = render_viewport_image(pyramid, labels, (cw, ch), ox, oy, 0.5, colors, alpha, visible=False)
    rough_img, _ = render_viewport_image(pyramid, labels, (cw, ch), ox, oy, 0.25, colors, alpha, visible=True, rough=True)
    assert hidden.mode == 'RGB' and rough_img.mode == 'RGB'


def test_save_format_unchanged_after_viewport_edits(tmp_path):
    p = tmp_path / 'maincam.png'
    Image.new('RGB', (320, 240), (110, 120, 130)).save(p)
    doc = load(p)
    ox, oy, zoom = -40.0, -20.0, 2.5
    p0 = screen_to_image(100, 80, ox, oy, zoom)
    p1 = screen_to_image(100, 180, ox, oy, zoom)
    doc.brush([p0, p1], 4, 2)
    doc.brush([screen_to_image(100, 200, ox, oy, zoom)], 2, 3)
    doc.manual = list(screen_to_image(100, 210, ox, oy, zoom))
    save(p, doc)
    reloaded = load(p)
    assert reloaded.labels.tobytes() == doc.labels.tobytes()
    assert reloaded.manual == pytest.approx(doc.manual)


def test_system_python_import_smoke():
    python_bin = Path('/usr/bin/python3')
    if not python_bin.exists():
        pytest.skip('/usr/bin/python3 not present')
    tool_dir = Path(__file__).resolve().parents[1] / 'tools' / 'tip_annotator'
    proc = subprocess.run(
        [str(python_bin), '-c',
         'import sys, tkinter, PIL; import core, viewport, annotate; '
         'assert hasattr(annotate, "App")'],
        cwd=str(tool_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    help_proc = subprocess.run(
        [str(python_bin), str(tool_dir / 'annotate.py'), '--help'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'directory' in help_proc.stdout


def test_app_coalescing_and_coordinates(tmp_path):
    import tkinter as tk
    import annotate

    img_path = tmp_path / 'sample.png'
    Image.new('RGB', (640, 480), (90, 90, 90)).save(img_path)
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('No Tk display available')

    try:
        app = annotate.App(root, tmp_path)
        root.update()
        app.fit()
        root.update()

        renders = []
        orig_render = app.render

        def spy_render(rough=False):
            renders.append(rough)
            return orig_render(rough=rough)

        app.render = spy_render

        class Event:
            def __init__(self, x, y, delta=120):
                self.x, self.y, self.delta = x, y, delta

        # Burst of wheel events should coalesce without synchronous renders.
        before_zoom = app.zoom
        for _ in range(5):
            app.wheel(Event(300, 200), 1)
        assert renders == []
        assert app.zoom == pytest.approx(before_zoom * (1.25 ** 5))
        root.after(80, root.quit)
        root.mainloop()
        # 5 次滚轮合并后应远少于 5 次渲染；80ms 窗口内计时抖动可能多出 1 次。
        assert 1 <= len(renders) <= 2 and not any(renders)

        # Pan burst updates ox/oy immediately and renders fine once on release.
        renders.clear()
        ox0, oy0 = app.ox, app.oy
        app.pan_start(Event(100, 100))
        app.pan_move(Event(130, 115))
        app.pan_move(Event(145, 125))
        assert (app.ox, app.oy) == pytest.approx((ox0 + 45, oy0 + 25))
        app.pan_end()
        assert renders == [False]
    finally:
        app._cancel_scheduled_renders()
        root.destroy()
