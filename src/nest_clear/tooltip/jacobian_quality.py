"""对刀站双相机雅可比的比例尺与条件数校验。"""

import math

import numpy as np

from .ref_cone_gap import LATERAL_COLUMN, observable_jacobian

MAX_CONDITION = 30.0
SCALE_TOLERANCE = 0.30


def check_station_jacobians(matrices, mm_per_px):
    """Return serializable diagnostics for saved or freshly fitted matrices."""
    reasons = []
    views = {}
    blocks = []
    for name, lateral in LATERAL_COLUMN.items():
        label = '正面' if name == 'front' else '侧面'
        axis = 'XY'[lateral]
        matrix = matrices.get(name)
        if matrix is None:
            reasons.append(f'{label}缺少雅可比')
            continue
        j = np.asarray(matrix, dtype=float)
        expected = 1 / mm_per_px[name]
        try:
            observable_jacobian(j, name)
        except ValueError as exc:
            reasons.append(f'{label}{exc}')
            continue
        blocks.append(j)
        metrics = {
            'expected_px_per_mm': expected,
            'lateral_norm_px_per_mm': float(np.linalg.norm(j[:, lateral])),
            'vertical_norm_px_per_mm': float(np.linalg.norm(j[:, 2])),
            'horizontal_response_px_per_mm': abs(float(j[0, lateral])),
            'vertical_response_px_per_mm': abs(float(j[1, 2])),
            'depth_crosstalk_px_per_mm': float(np.linalg.norm(j[:, 1 - lateral])),
        }
        views[name] = metrics
        lower = expected * (1 - SCALE_TOLERANCE)
        upper = expected * (1 + SCALE_TOLERANCE)
        for key, description in (
            ('lateral_norm_px_per_mm', f'{axis} 列模长'),
            ('vertical_norm_px_per_mm', 'Z 列模长'),
            ('horizontal_response_px_per_mm', f'{axis} 横向响应'),
            ('vertical_response_px_per_mm', 'Z 竖向响应'),
        ):
            value = metrics[key]
            if not lower <= value <= upper:
                reasons.append(f'{label} {description} {value:.1f} px/mm，偏离比例尺 {expected:.1f} 超过 30%')
        depth = metrics['depth_crosstalk_px_per_mm']
        if depth > SCALE_TOLERANCE * expected:
            reasons.append(f'{label}景深方向 {"YX"[lateral]} 串扰 {depth:.1f} px/mm，超过 {SCALE_TOLERANCE * expected:.1f}')

    condition = None
    if len(blocks) == len(LATERAL_COLUMN):
        joint = np.vstack(blocks)
        value = float(np.linalg.cond(joint))
        if math.isfinite(value):
            condition = value
        if condition is None or condition > MAX_CONDITION:
            reasons.append(f'联合雅可比条件数 {value:.1f} 超过 {MAX_CONDITION:g}')
    return {'passed': not reasons, 'reason': '；'.join(reasons), 'views': views,
            'condition_number': condition, 'max_condition': MAX_CONDITION,
            'scale_tolerance': SCALE_TOLERANCE}
