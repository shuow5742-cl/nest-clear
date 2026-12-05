"""重复定位盘号、逐次结果及日报和界面共用的坐标统计。"""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
from statistics import mean, pstdev

from nest_clear.film_mode import _write_state, mode_lock
from nest_clear.paths import supervisor_state_file


def result_path(root, day: date):
    return Path(root) / 'repeat_position' / f'{day.isoformat()}.jsonl'


def reserve_round(root, day: date):
    """开盘就分配轮次，空盘、未完成盘和重启也占一轮。"""
    path = Path(root) / 'state' / 'repeat_position_rounds.json'
    key = day.isoformat()
    with mode_lock(root):
        try:
            counters = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            counters = {}
        if not isinstance(counters, dict) or any(type(value) is not int or value < 0
                                                 for value in counters.values()):
            raise ValueError('重复定位轮次记录须为日期到非负整数的映射。')
        previous = counters.get(key)
        if previous is None:
            previous = max((row['round'] for row in read_results(root, day)), default=0)
        number = previous + 1
        counters[key] = number
        _write_state(path, counters)
    return number


def last_plc_init(root, started_at):
    """读取父程序已有的初始化时间戳，限定在本盘开盘之前。"""
    try:
        state = json.loads(supervisor_state_file(root).read_text(encoding='utf-8'))
        value = state.get('plc_init_at')
    except (OSError, ValueError, AttributeError):
        return None
    return value if type(value) in (int, float) and 0 < value <= started_at else None


def append_result(root, day, row):
    path = result_path(root, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def read_results(root, day):
    rows = []
    try:
        with result_path(root, day).open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (isinstance(row, dict) and isinstance(row.get('label'), str)
                        and type(row.get('round')) is int and isinstance(row.get('outcome'), str)
                        and isinstance(row.get('approach'), list) and len(row['approach']) == 2
                        and all(type(value) in (int, float) and math.isfinite(value) for value in row['approach'])):
                    rows.append(row)
    except FileNotFoundError:
        pass
    return rows


def actual_xyz(row):
    xyz = row.get('plc_actual_xyz')
    if (row.get('outcome') == '重合' and isinstance(xyz, (list, tuple)) and len(xyz) == 3
            and all(type(value) in (int, float) and math.isfinite(value) for value in xyz)):
        return tuple(xyz)
    return None


def vector(values):
    return ' / '.join(f'{value:.3f}' for value in values) if values is not None else '—'


def direction(row):
    x, y = row['approach']
    return (('X−' if x < 0 else 'X+' if x > 0 else '') +
            ('Y−' if y < 0 else 'Y+' if y > 0 else ''))


def _ranges(points):
    return tuple(max(axis) - min(axis) for axis in zip(*points)) if points else None


@dataclass
class Statistics:
    rounds: list[int]
    by_label: dict
    ranges: dict
    stddev: dict
    translations: dict
    residual_ranges: dict


def statistics(rows):
    """用首轮同标签同方向配对，各标签以相同权重估算整体平移。"""
    by_label = defaultdict(lambda: defaultdict(list))
    measured = defaultdict(dict)
    for row in rows:
        label, number = row['label'], row['round']
        by_label[label][number].append(row)
        xyz = actual_xyz(row)
        if xyz is not None:
            measured[number][label, tuple(row['approach'])] = xyz

    rounds = sorted({row['round'] for row in rows})
    baseline = measured[1]
    translations = {}
    residuals = defaultdict(list)
    for number in rounds:
        differences = defaultdict(list)
        for key, xyz in measured[number].items():
            if key in baseline:
                differences[key[0]].append(tuple(a - b for a, b in zip(xyz, baseline[key])))
        label_means = [tuple(map(mean, zip(*points))) for points in differences.values()]
        translation = tuple(map(mean, zip(*label_means))) if label_means else None
        translations[number] = (translation, len(label_means))
        if translation is not None:
            for (label, _approach), xyz in measured[number].items():
                residuals[label].append(tuple(a - b for a, b in zip(xyz, translation)))

    ranges, stddev = {}, {}
    for label, entries in by_label.items():
        points = [xyz for records in entries.values() for row in records
                  if (xyz := actual_xyz(row)) is not None]
        ranges[label] = _ranges(points)
        stddev[label] = tuple(map(pstdev, zip(*points))) if points else None
    return Statistics(rounds, by_label, ranges, stddev, translations,
                      {label: _ranges(residuals[label]) for label in by_label})
