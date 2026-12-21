"""Devanagari/Latin text rendering + cinematic overlay helpers for the reel builder.

Pillow in this sandbox is built without libraqm, so Devanagari is shaped with
HarfBuzz and rasterised glyph-by-glyph with FreeType. That gives correct
conjuncts, matras and reordering.
"""
import os
import numpy as np
import uharfbuzz as hb
import freetype
from PIL import Image, ImageDraw, ImageFilter

_F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "fonts")
FONT_BOLD = os.path.join(_F, "Amitai-ExtraBold.ttf")   # display: headlines, cards, subtitles
FONT_MED = os.path.join(_F, "Amitai-SemiBold.ttf")     # UI labels, small text
FONT_LATIN = os.path.join(_F, "Amitai-Bold.ttf")       # latin/ASCII UI text
FONT_LATIN_R = os.path.join(_F, "Amitai-Regular.ttf")


class Face:
    """A font face with HarfBuzz shaping + FreeType raster at a fixed pixel size."""

    def __init__(self, path, size):
        self.path = path
        self.size = size
        raw = open(path, "rb").read()
        self.hb_face = hb.Face(raw)
        self.hb_font = hb.Font(self.hb_face)
        self.upem = self.hb_face.upem
        self.scale = size / self.upem
        self.ft = freetype.Face(path)
        self.ft.set_char_size(size * 64)
        asc = self.hb_font.get_font_extents("ltr")
        self.ascent = asc.ascender * self.scale
        self.descent = -asc.descender * self.scale
        self._cache = {}
        self._adv_cache = {}

    # -- shaping ---------------------------------------------------------
    def shape(self, text, max_width=None):
        """Return list of (glyphs, clusters) lines, each glyph = (codepoint, x, y)."""
        lines = []
        for line in text.split("\n"):
            if max_width is None:
                lines.append(self._shape_line(line))
                continue
            words = line.split(" ")
            cur = []
            cur_w = 0.0
            for w in words:
                g, adv = self._shape_line(w)
                if cur and cur_w + adv > max_width:
                    lines.append((cur, cur_w))
                    cur, cur_w = [], 0.0
                if cur:
                    # restore the space that was split away
                    sp = self._space_adv()
                    cur.append(("space", cur_w, 0.0, 0))
                    cur_w += sp
                cur.append(("word", cur_w, g, adv))
                cur_w += adv
            lines.append(self._flatten(cur, cur_w))
        return lines

    def _space_adv(self):
        key = " "
        if key not in self._adv_cache:
            buf = hb.Buffer()
            buf.add_str(" ")
            buf.guess_segment_properties()
            hb.shape(self.hb_font, buf, {})
            self._adv_cache[key] = sum(p.x_advance for p in buf.glyph_positions) * self.scale
        return self._adv_cache[key]

    def _shape_line(self, text):
        if text == "":
            return [], 0.0
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb_font, buf, {})
        glyphs = []
        x = 0.0
        for gi, gp in zip(buf.glyph_infos, buf.glyph_positions):
            glyphs.append((gi.codepoint, x + gp.x_offset * self.scale,
                           -gp.y_offset * self.scale, gi.cluster))
            x += gp.x_advance * self.scale
        return glyphs, x

    def _flatten(self, parts, width):
        out = []
        for kind, x0, g, adv in parts:
            if kind == "space":
                continue
            for cp, gx, gy, cl in g:
                out.append((cp, x0 + gx, gy, cl))
        return out, width

    # -- raster ----------------------------------------------------------
    def _bitmap(self, cp):
        if cp in self._cache:
            return self._cache[cp]
        self.ft.load_glyph(cp, freetype.FT_LOAD_RENDER)
        b = self.ft.glyph.bitmap
        if b.width == 0 or b.rows == 0:
            val = (None, 0, 0)
        else:
            arr = np.array(b.buffer, np.uint8).reshape(b.rows, b.pitch)[:, :b.width].copy()
            val = (arr, self.ft.glyph.bitmap_left, self.ft.glyph.bitmap_top)
        self._cache[cp] = val
        return val

    def draw(self, canvas, text, origin, fill=(255, 255, 255), max_width=None,
             align="left", line_height=1.45, alpha_mask=None, baseline_shift=0.0):
        """Draw text onto a float32 alpha canvas (H, W). Returns total height used."""
        lines = self.shape(text, max_width)
        lh = self.size * line_height
        y = origin[1]
        total_h = lh * len(lines)
        for glyphs, width in lines:
            if align == "center":
                x0 = origin[0] - width / 2.0
            elif align == "right":
                x0 = origin[0] - width
            else:
                x0 = origin[0]
            base_y = y + self.ascent + baseline_shift
            for cp, gx, gy, cl in glyphs:
                arr, left, top = self._bitmap(cp)
                if arr is None:
                    continue
                px = int(round(x0 + gx)) + left
                py = int(round(base_y + gy)) - top
                h, w = arr.shape
                H, W = canvas.shape
                x1, y1 = px + w, py + h
                sx0, sy0 = max(px, 0), max(py, 0)
                sx1, sy1 = min(x1, W), min(y1, H)
                if sx1 <= sx0 or sy1 <= sy0:
                    continue
                sub = arr[sy0 - py:sy1 - py, sx0 - px:sx1 - px]
                if alpha_mask is not None:
                    a = alpha_mask[sy0:sy1, sx0:sx1]
                    if np.isscalar(a):
                        sub = (sub * a).astype(np.uint8)
                    else:
                        sub = (sub.astype(np.float32) * a[:, None] if a.ndim == 1 else sub.astype(np.float32) * a).astype(np.uint8)
                np.maximum(canvas[sy0:sy1, sx0:sx1], sub, out=canvas[sy0:sy1, sx0:sx1])
            y += lh
        return total_h

    def measure(self, text, max_width=None):
        lines = self.shape(text, max_width)
        return max((w for _, w in lines), default=0.0), self.size * 1.45 * len(lines)


FACE_CACHE = {}


def face(path, size):
    size = int(round(size))
    key = (path, size)
    if key not in FACE_CACHE:
        FACE_CACHE[key] = Face(path, size)
    return FACE_CACHE[key]


def text_image(text, size, fill=(255, 255, 255, 255), font=None, max_width=None,
               align="left", line_height=1.45, pad=18, stroke=0.0):
    """Render text to an RGBA PIL image, tightly cropped."""
    f = face(font or FONT_BOLD, size)
    w, h = f.measure(text, max_width)
    # never clip tall Devanagari stacks: reserve a full line box plus extra headroom
    W = int(w + pad * 2 + stroke * 2) + 4
    H = int(max(h, size * 1.5) + pad * 2 + stroke * 2) + 12
    mask = np.zeros((H, W), np.uint8)
    if align == "center":
        ox = W / 2.0
    elif align == "right":
        ox = W - pad - stroke
    else:
        ox = pad + stroke
    f.draw(mask, text, (ox, pad + stroke), max_width=max_width,
           align=align, line_height=line_height)
    if stroke:
        # cheap outline: blurred max-pooled mask behind the text
        m = Image.fromarray(mask).filter(ImageFilter.MaxFilter(9))
        out_mask = np.maximum(np.array(m), mask)
    else:
        out_mask = mask
    img = Image.new("RGBA", (W, H), fill[:3] + (0,))
    a = Image.fromarray(out_mask)
    img.putalpha(a)
    if fill[3] != 255:
        arr = np.array(img)
        arr[..., 3] = (arr[..., 3].astype(np.float32) * (fill[3] / 255.0)).astype(np.uint8)
        img = Image.fromarray(arr)
    return img


def rounded_panel(w, h, radius=28, color=(8, 12, 18), alpha=185, border=None, border_w=2):
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=color + (alpha,),
                        outline=(border + (255,)) if border else None, width=border_w)
    return img


def bloom(img_rgba, radius=14, strength=0.75):
    """Additive glow around bright pixels — used for phone/UI lighting."""
    a = np.array(img_rgba).astype(np.float32)
    lum = a[..., :3].max(axis=2) * (a[..., 3] / 255.0)
    g = Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius))
    glow = np.array(g).astype(np.float32) * strength
    glow = np.stack([glow, glow * 0.92, glow * 0.8], axis=2)
    rgb = np.clip(a[..., :3] + glow, 0, 255)
    alpha = np.clip(a[..., 3] + glow.max(axis=2) * 0.35, 0, 255)
    out = np.dstack([rgb, alpha]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def vignette(w, h, strength=0.62, power=2.2):
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w / 2.0, h / 2.0
    r = np.sqrt(((xx - cx) / (w * 0.62)) ** 2 + ((yy - cy) / (h * 0.62)) ** 2)
    v = np.clip(r / 1.15, 0, 1) ** power
    return (1.0 - strength * v).astype(np.float32)


def film_grain(w, h, frames=8, amount=7):
    rng = np.random.default_rng(7)
    out = []
    for _ in range(frames):
        n = rng.normal(0, amount, (h, w)).astype(np.float32)
        out.append(np.repeat(n[:, :, None], 3, axis=2))
    return out


def cover_crop(img, w, h, supersample=1.0):
    """Center-crop to the target aspect ratio then resize to (w*h*supersample)."""
    tw, th = w * supersample, h * supersample
    iw, ih = img.size
    scale = max(tw / iw, th / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    img = img.resize((nw, nh), Image.LANCZOS)
    left = (nw - tw) / 2.0
    top = (nh - th) / 2.0
    return img.crop((int(left), int(top), int(left + tw), int(top + th)))
