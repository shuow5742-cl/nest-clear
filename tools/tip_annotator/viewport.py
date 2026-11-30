"""Pure Pillow image pyramid and viewport rendering helpers; no display required."""
import math
from PIL import Image

PYRAMID_SCALES = (1, 2, 4, 8)


def screen_to_image(sx, sy, ox, oy, zoom):
    """Convert canvas coordinates (sx, sy) to image coordinates (ix, iy)."""
    return (sx - ox) / zoom, (sy - oy) / zoom


def image_to_screen(ix, iy, ox, oy, zoom):
    """Convert image coordinates (ix, iy) to canvas coordinates (sx, sy)."""
    return ox + ix * zoom, oy + iy * zoom


def build_pyramid(image, scales=PYRAMID_SCALES):
    """Pre-generate downsampled grayscale pyramid levels for faster zoomed-out rendering."""
    w, h = image.size
    levels = {1: image}
    prev_img = image
    for scale in sorted(scales):
        if scale <= 1:
            continue
        nw = max(1, round(w / scale))
        nh = max(1, round(h / scale))
        if (nw, nh) == prev_img.size:
            levels[scale] = prev_img
        else:
            prev_img = prev_img.resize((nw, nh), Image.Resampling.BOX)
            levels[scale] = prev_img
    return levels


def choose_pyramid_scale(zoom, rough=False, available_scales=PYRAMID_SCALES):
    """Pick the coarsest pyramid scale whose sampling stays crisp for the current zoom."""
    limit = 2.1 if rough else 1.05
    for scale in sorted(available_scales, reverse=True):
        if scale > 1 and zoom * scale <= limit:
            return scale
    return 1


def compute_viewport_crop(image_size, pyramid_size, canvas_size, ox, oy, zoom):
    """Compute visible crop boxes and canvas placement for the current viewport."""
    w, h = image_size
    pw, ph = pyramid_size
    cw, ch = canvas_size
    if w <= 0 or h <= 0 or pw <= 0 or ph <= 0 or cw < 2 or ch < 2 or zoom <= 0:
        return None

    x0 = max(0, int(-ox / zoom))
    y0 = max(0, int(-oy / zoom))
    x1 = min(w, int((cw - ox) / zoom) + 2)
    y1 = min(h, int((ch - oy) / zoom) + 2)
    if x1 <= x0 or y1 <= y0:
        return None

    sx = pw / w
    sy = ph / h
    px0 = max(0, int(x0 * sx))
    py0 = max(0, int(y0 * sy))
    px1 = min(pw, max(px0 + 1, math.ceil(x1 * sx)))
    py1 = min(ph, max(py0 + 1, math.ceil(y1 * sy)))

    rx0, ry0 = px0 / sx, py0 / sy
    rx1, ry1 = px1 / sx, py1 / sy
    out_w = max(1, round((rx1 - rx0) * zoom))
    out_h = max(1, round((ry1 - ry0) * zoom))

    lx0 = max(0, int(rx0))
    ly0 = max(0, int(ry0))
    lx1 = min(w, max(lx0 + 1, math.ceil(rx1)))
    ly1 = min(h, max(ly0 + 1, math.ceil(ry1)))

    dest_x, dest_y = image_to_screen(rx0, ry0, ox, oy, zoom)
    return {
        'pyramid_box': (px0, py0, px1, py1),
        'label_box': (lx0, ly0, lx1, ly1),
        'output_size': (out_w, out_h),
        'canvas_pos': (dest_x, dest_y),
    }


def make_label_luts(colors, alpha_pct):
    """Build 256-entry RGB+alpha lookup tables for single-pass label compositing."""
    alpha_byte = max(0, min(255, round(alpha_pct * 255 / 100)))
    r_lut = [0] * 256
    g_lut = [0] * 256
    b_lut = [0] * 256
    a_lut = [0] * 256
    for value, hex_color in colors.items():
        if not 0 <= value < 256:
            continue
        code = hex_color.lstrip('#')
        r_lut[value] = int(code[0:2], 16)
        g_lut[value] = int(code[2:4], 16)
        b_lut[value] = int(code[4:6], 16)
        a_lut[value] = alpha_byte
    return r_lut, g_lut, b_lut, a_lut


def render_viewport_image(pyramid, labels, canvas_size, ox, oy, zoom,
                          colors, alpha_pct, visible=True, rough=False, luts=None):
    """Render only the visible viewport crop (base pyramid + label mask overlay)."""
    base = pyramid[1]
    scale = choose_pyramid_scale(zoom, rough=rough, available_scales=pyramid.keys())
    src = pyramid[scale]
    crop_info = compute_viewport_crop(base.size, src.size, canvas_size, ox, oy, zoom)
    if crop_info is None:
        return None

    out_size = crop_info['output_size']
    cropped = src.crop(crop_info['pyramid_box'])
    if cropped.size != out_size:
        resample = Image.Resampling.NEAREST if (rough or zoom >= 1.0) else Image.Resampling.BILINEAR
        cropped = cropped.resize(out_size, resample)
    img = cropped.convert('RGB')

    if visible and alpha_pct > 0 and labels is not None:
        lbl = labels.crop(crop_info['label_box'])
        if lbl.getbbox() is not None:
            if lbl.size != out_size:
                lbl = lbl.resize(out_size, Image.Resampling.NEAREST)
            r_lut, g_lut, b_lut, a_lut = luts if luts is not None else make_label_luts(colors, alpha_pct)
            color_img = Image.merge('RGB', (lbl.point(r_lut), lbl.point(g_lut), lbl.point(b_lut)))
            mask = lbl.point(a_lut)
            img.paste(color_img, mask=mask)

    return img, crop_info['canvas_pos']
