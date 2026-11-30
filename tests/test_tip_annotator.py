import json
import math
import random
import sys
from pathlib import Path
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'tip_annotator'))
from core import CONE, Document, derive_cone, load, save, paths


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
