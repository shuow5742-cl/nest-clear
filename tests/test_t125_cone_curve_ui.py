from types import SimpleNamespace

import numpy as np
import pytest

from nest_clear.tooloffset.cone_depth import fit_contact_z, fit_tenengrad_peak
from nest_clear.tooloffset.cone_depth_plot import render_cone_depth_plot


def sample_data():
    def scan(zs):
        return [
            {
                'z_actual': float(z),
                'tenengrad': 8.0 + 48.0 * np.exp(-((z + 18.35) / 0.95) ** 2),
                'erf_width_px': 1.5 + 1.7 * np.sqrt(0.12 + (z + 18.35) ** 2),
            }
            for z in zs
        ]

    stops = [
        {
            'actual_xyz': [130, 70, z],
            'conservative_gap_mm': gap,
            'gap_px': {'front': 67.0 * (z + 25.41) + noise, 'side': 71.0 * (z + 25.39) - noise},
        }
        for z, gap, noise in ((-24.78, 0.61, 0.1), (-24.99, 0.40, -0.3), (-25.18, 0.21, 0.12))
    ]
    return scan(np.linspace(-21, -15, 31)), scan(np.linspace(-18.85, -17.85, 21)), stops


@pytest.mark.parametrize('state', ['empty', 'search', 'fitted', 'failed', 'approach'])
def test_render_cone_curve(state):
    search, fine, stops = sample_data()
    params = {
        'empty': {},
        'search': {'search_rows': [*search, {'z_actual': -14.8, 'tenengrad': None}]},
        'fitted': {'search_rows': search, 'medium_rows': search[8:-8], 'fine_rows': fine, 'focus_z': -18.35,
                   'tenengrad_fit': fit_tenengrad_peak(fine), 'focus_uncertainty': 0.003},
        'failed': {'search_rows': search, 'focus_failure': '锥尖最清晰位置超出范围'},
        'approach': {'approach_stops': stops, 'approach_fit': fit_contact_z(stops)},
    }
    image = render_cone_depth_plot(**params[state])
    assert image.shape == (600, 1600, 3)
    assert image.dtype == np.uint8
    if state != 'empty':
        waiting = render_cone_depth_plot()
        panel = slice(806, 1600) if state == 'approach' else slice(16, 794)
        assert not np.array_equal(image[:, panel], waiting[:, panel])


def test_offset_cone_layout_switches_picture_slots(tmp_path, monkeypatch):
    from nest_clear.cone_depth_mode import read_mode, write_mode
    from nest_clear.paths import live_image_file
    from nest_clear.ui import app
    from test_ui_headless import Widget

    class Card(Widget):
        def __init__(self, parent, title, theme):
            super().__init__(parent)
            self.title_label = Widget(self, text=title)
            self.body = Widget(self)

    class Picture(Widget):
        def __init__(self, parent, path, theme):
            super().__init__(parent)
            self.path = path

    monkeypatch.setattr(app.tk, 'Frame', Widget)
    monkeypatch.setattr(app.tk, 'Label', Widget)
    monkeypatch.setattr(app.tk, 'Button', Widget)
    monkeypatch.setattr(app.ttk, 'Button', Widget)
    monkeypatch.setattr(app, 'Card', Card)
    monkeypatch.setattr(app, 'Picture', Picture)
    monkeypatch.setattr(app, 'KeyValueGrid', lambda parent, *args: Widget(parent))
    ui = object.__new__(app.App)
    ui.directory = tmp_path
    ui.started_at_ns = 0
    ui.offset = Widget()
    ui.pictures = []
    ui.theme = SimpleNamespace(body=('sans', 10), title=('sans', 11), mono=('mono', 10), status=('sans', 10))
    ui.build_offset()

    assert all(slot.visible for slot in ui.offset_tri_slots)
    assert not ui.offset_cone_curve.visible
    assert ui.offset_cone_curve not in ui.pictures
    assert ui.offset_cone_curve.options['column'] == 1
    assert ui.offset_cone_curve.options['columnspan'] == 5

    write_mode(tmp_path, True)
    ui.update_offset_cone_layout(read_mode(tmp_path))
    assert ui.offset_tri_slots[0].visible
    assert not any(slot.visible for slot in ui.offset_tri_slots[1:])
    assert ui.offset_cone_curve.visible
    assert ui.offset_cone_curve.path == live_image_file(tmp_path, 'tooloffset_cone_curve')
    assert ui.offset_cone_curve in ui.pictures
    assert '逼近外推' in ui.offset_tri_title_label.cget('text')
    assert ui.offset_image_rows.row_options[0]['minsize'] > 140

    write_mode(tmp_path, False)
    ui.update_offset_cone_layout(read_mode(tmp_path))
    assert all(slot.visible for slot in ui.offset_tri_slots)
    assert not ui.offset_cone_curve.visible
    assert ui.offset_cone_curve not in ui.pictures
    assert ui.offset_tri_title_label.cget('text') == '主相机三角定位视角叠加图 · 点击放大'
    assert ui.offset_image_rows.row_options[0] == {'minsize': 140, 'weight': 1}
    assert ui.offset_image_rows.row_options[1] == {'minsize': 250, 'weight': 2}
