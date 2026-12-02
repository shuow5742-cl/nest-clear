#!/usr/bin/env python3
"""生成 A4 料盘专用 V6 标定纸（255x125 mm、44 点），600 dpi 渲染并自检。"""
from make_pick_accuracy_sheet_v5 import generate
from nest_clear.pickaccuracy.layout import V5_TARGET_ZONE_UV, V6_DATE, v6_nominal_targets, v6_paper_targets

NAME = '燕窝二代_挑取精度标定纸_V6_料盘44点_20261202'
# 将 V5 的印刷目标区框下边移到 V6 最下排靶卡下方，保留 1 mm 间隔。
TARGET_ZONE_UV = (*V5_TARGET_ZONE_UV[:2], 14.0, V5_TARGET_ZONE_UV[3])


if __name__ == '__main__':
    generate(__doc__, NAME, v6_paper_targets(), sheet='v6', date=V6_DATE,
             nominal_targets=v6_nominal_targets, target_zone=TARGET_ZONE_UV)
