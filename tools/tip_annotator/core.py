"""Pure Pillow annotation operations and persistence; no display required."""
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from PIL import Image, ImageDraw, ImageChops


CONE = 4


def fit_side(points):
    """Fit x = slope*y + intercept, rejecting perpendicular residuals over 2 px."""
    if len(points) < 6:
        return None
    sample = points[::max(1, math.ceil(len(points) / 64))]
    half = len(sample) // 2
    slope = median((x1 - x0) / (y1 - y0)
                   for x0, y0 in sample[:half] for x1, y1 in sample[half:])
    intercept = median(x - slope*y for x, y in points)
    for _ in range(5):
        limit = 2 * math.hypot(1, slope)
        inliers = [(x, y) for x, y in points if abs(x - slope*y - intercept) <= limit]
        if len(inliers) < 6 or inliers[-1][1] - inliers[0][1] < 5:
            return None
        cx = sum(x for x, _ in inliers) / len(inliers)
        cy = sum(y for _, y in inliers) / len(inliers)
        slope = (sum((y-cy)*(x-cx) for x, y in inliers)
                 / sum((y-cy)**2 for _, y in inliers))
        intercept = cx - slope*cy
        if len(inliers) == len(points):
            break
        points = inliers
    return {'slope': slope, 'intercept': intercept, 'bottom_y': points[-1][1]}


def derive_cone(labels):
    mask = labels.point([int(value == CONE) for value in range(256)])
    count = mask.histogram()[1]
    result = {'pixel_count': count}
    if count < 24:
        return {**result, 'status': '标准尖掩膜不足'}

    w, h = mask.size
    _, top, _, bottom = mask.getbbox()
    data = mask.tobytes()
    rows = []
    for y in range(top, bottom):
        row = data[y*w:(y+1)*w]
        # Require a short run to exclude isolated speckles when locating the body.
        if b'\x01\x01\x01' in row:
            rows.append((y, row.index(1), row.rindex(1)))
    if len(rows) < 6:
        return {**result, 'status': '标准尖侧边拟合点不足'}

    body_top = rows[0][0] + max(1, math.ceil((rows[-1][0] - rows[0][0] + 1) * .03))
    body = [(y, left, right) for y, left, right in rows if max(3, body_top) <= y < h-3]
    left = fit_side([(x, y) for y, x, _ in body if 3 <= x < w-3])
    right = fit_side([(x, y) for y, _, x in body if 3 <= x < w-3])
    if left is None or right is None:
        return {**result, 'status': '标准尖侧边拟合点不足'}

    ml, bl = left['slope'], left['intercept']
    mr, br = right['slope'], right['intercept']
    al, ar = math.atan(ml), math.atan(mr)
    if abs(ar-al) < math.radians(2):
        return {**result, 'status': '标准尖两侧边近平行'}
    vy = (bl-br) / (mr-ml)
    vx = ml*vy + bl
    if ar < al or vy >= body_top:
        return {**result, 'status': '标准尖侧边未在顶部上方相交'}
    angle = (al+ar) / 2
    dx, dy = -math.sin(angle), -math.cos(angle)

    # Use the fitted wedge and local pixel support to reject stray paint above the top.
    projections = []
    for y, first, last in rows:
        offset = y*w
        start = max(first, math.ceil(ml*y+bl-2))
        end = min(last, math.floor(mr*y+br+2))
        for x in range(start, end+1):
            i = offset + x
            if not data[i]:
                continue
            below = y+1 < h and data[i+w]
            above = y > 0 and data[i-w]
            beside = (x > 0 and data[i-1]) or (x+1 < w and data[i+1])
            if (below and (above or beside)) or (above and beside):
                projections.append(((x-vx)*dx + (y-vy)*dy, -(x-vx)*dy + (y-vy)*dx))
    if not projections:
        return {**result, 'status': '标准尖顶部像素不足'}
    projections.sort(reverse=True)
    leading = projections[0][0]
    tail = projections[:math.ceil(len(projections) * .005)]
    # A tall cone's upper 0.5% can span several rows. Keep the median on the
    # rasterized top face instead of letting the size of the body pull it down.
    top_projection = median(p for p, _ in tail if p >= leading-1)
    band = [across for p, across in projections if p >= leading-2]
    return {**result, 'status': 'ok', 'left_side': left, 'right_side': right,
            'axis': {'point': [vx, vy], 'direction': [dx, dy]}, 'vertex': [vx, vy],
            'tip': [vx+top_projection*dx, vy+top_projection*dy],
            'half_angle_deg': math.degrees(ar-al)/2,
            'platform_width_px': max(band) - min(band) + 1}


class Document:
    def __init__(self, image, labels=None):
        self.image = image.convert('L')
        self.labels = labels.copy().convert('L') if labels is not None else Image.new('L', image.size)
        if self.labels.size != self.image.size:
            raise ValueError('标注尺寸与图片不一致')
        self.undo_stack, self.redo_stack = [], []
        self.manual = None
        self.cone_manual = None
        self.threshold_enabled, self.threshold = False, 127

    def apply(self, shape, value, threshold=False):
        if threshold and value:
            allowed = self.image.point(lambda p: 255 if p <= self.threshold else 0)
            shape = ImageChops.multiply(shape, allowed)
        before = self.labels.copy()
        self.labels.paste(value, mask=shape)
        if ImageChops.difference(before, self.labels).getbbox():
            self.undo_stack.append(before)
            self.undo_stack = self.undo_stack[-30:]
            self.redo_stack.clear()

    def brush(self, points, size, value, threshold=False):
        if not points: return
        mask = Image.new('L', self.image.size)
        draw = ImageDraw.Draw(mask)
        # Round ends and joins, with the requested diameter in image pixels.
        r = (size - 1) / 2
        if len(points) > 1: draw.line(points, fill=255, width=size, joint='curve')
        for x, y in points:
            draw.rectangle((round(x), round(y), round(x), round(y)), fill=255) if size == 1 else draw.ellipse((round(x-r), round(y-r), round(x-r)+size-1, round(y-r)+size-1), fill=255)
        self.apply(mask, value, threshold)

    def polygon(self, points, value, threshold=False):
        if len(points) < 3: return
        mask = Image.new('L', self.image.size)
        ImageDraw.Draw(mask).polygon(points, fill=255)
        self.apply(mask, value, threshold)

    def clear_class(self, value):
        self.apply(self.labels.point(lambda p: 255 if p == value else 0), 0)

    def clear_all(self):
        if self.labels.getbbox() or self.manual is not None or self.cone_manual is not None:
            self.remember_annotations()
            self.labels.paste(0, (0, 0, *self.labels.size))
            self.manual = self.cone_manual = None

    def annotation_state(self):
        return (self.labels.copy(), self.manual[:] if self.manual is not None else None,
                self.cone_manual[:] if self.cone_manual is not None else None)

    def remember_annotations(self):
        self.undo_stack.append(self.annotation_state())
        self.undo_stack = self.undo_stack[-30:]
        self.redo_stack.clear()

    def copy_annotations(self, previous):
        self.remember_annotations()
        self.labels, self.manual, self.cone_manual = previous.annotation_state()

    def undo(self):
        if self.undo_stack:
            state = self.undo_stack.pop()
            if isinstance(state, tuple):
                self.redo_stack.append(self.annotation_state())
                self.labels, self.manual, self.cone_manual = state
            else:
                self.redo_stack.append(self.labels.copy()); self.labels = state

    def redo(self):
        if self.redo_stack:
            state = self.redo_stack.pop()
            if isinstance(state, tuple):
                self.undo_stack.append(self.annotation_state())
                self.labels, self.manual, self.cone_manual = state
            else:
                self.undo_stack.append(self.labels.copy()); self.labels = state

    def derive(self):
        # Principal axis of the body, oriented toward the tip-mask centroid.
        # PCA uses all body pixels and supports needles at any rotation.
        w, h = self.labels.size
        counts = [0, 0]; sums = [[0., 0.], [0., 0.]]
        xx = xy = yy = 0.
        data = self.labels.load()
        for y in range(h):
            for x in range(w):
                v = data[x, y]
                if v == 2:
                    counts[0] += 1; sums[0][0] += x; sums[0][1] += y
                    xx += x*x; xy += x*y; yy += y*y
                elif v == 3:
                    counts[1] += 1; sums[1][0] += x; sums[1][1] += y
        if not counts[0] or not counts[1]:
            missing = '针身' if not counts[0] else '针尖'
            return {'status': '缺少标注：' + missing}
        n = counts[0]; cx, cy = sums[0][0]/n, sums[0][1]/n
        a, b, c = xx/n-cx*cx, xy/n-cx*cy, yy/n-cy*cy
        if n < 2 or (abs(a-c) < 1e-12 and abs(b) < 1e-12):
            return {'status': '针身标注不足，无法确定中轴线'}
        angle = .5 * math.atan2(2*b, a-c); dx, dy = math.cos(angle), math.sin(angle)
        tx, ty = sums[1][0]/counts[1]-cx, sums[1][1]/counts[1]-cy
        if dx*tx + dy*ty < 0: dx, dy = -dx, -dy
        best = float('-inf'); far = None
        for y in range(h):
            for x in range(w):
                if data[x, y] == 3:
                    projection = (x-cx)*dx + (y-cy)*dy
                    if projection > best: best, far = projection, [x, y]
        return {'status': 'ok', 'axis': {'point': [cx, cy], 'direction': [dx, dy]},
                'farthest_tip': far, 'tool_tip': [cx+best*dx, cy+best*dy]}


def paths(path):
    path = Path(path); base = path.parent / 'annotations' / path.stem
    return Path(str(base) + '.labels.png'), Path(str(base) + '.json')


def save(path, doc):
    labels, metadata = paths(path); labels.parent.mkdir(parents=True, exist_ok=True)
    result = doc.derive(); hist = doc.labels.histogram()
    record = {'pixel_counts': {'背景': hist[0], '黑胶': hist[1], '针身': hist[2], '针尖': hist[3]},
              'derived': result, 'manual_tip': doc.manual,
              'cone': {**derive_cone(doc.labels), 'manual_tip': doc.cone_manual},
              'threshold_enabled': doc.threshold_enabled, 'threshold': doc.threshold,
              'saved_at': datetime.now(timezone.utc).isoformat()}
    doc.labels.save(labels); metadata.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')


def load(path):
    image = Image.open(path); labels, metadata = paths(path)
    doc = Document(image, Image.open(labels) if labels.exists() else None)
    if metadata.exists():
        record = json.loads(metadata.read_text(encoding='utf-8'))
        doc.manual = record.get('manual_tip'); doc.threshold = record.get('threshold', 127)
        doc.cone_manual = record.get('cone', {}).get('manual_tip')
        doc.threshold_enabled = record.get('threshold_enabled', False)
    return doc
