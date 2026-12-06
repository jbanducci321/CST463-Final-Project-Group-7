"""CAPTCHA generator styled to look like the Kaggle "captcha-version-2-images" dataset.

Used by generate_captchas.ipynb (side-by-side preview) and make_pool.ipynb (the saved pool
of generated training images). Every setting was tuned by measuring all 1,070 real images;
see the notes in generate_captchas.ipynb and the docstrings below.

This file lives in synthetic/ on purpose: the project's own captcha.py in the repo root would
shadow the `captcha` library if this were imported from there.
"""

import random
from pathlib import Path

import matplotlib
import numpy as np
from captcha.image import ImageCaptcha
from PIL import Image, ImageChops, ImageDraw, ImageFilter

CHARS = "2345678bcdefgmnpwxy"
WIDTH, HEIGHT = 200, 50

# font that ships with matplotlib, so it works on every computer
FONT = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")


class DatasetStyleCaptcha(ImageCaptcha):
    character_rotate = (-8, 8)      # real letters are nearly upright (library default is (-30, 30))
    word_space_probability = 1.0    # never insert random gaps between characters
    word_offset_dx = 0.1            # neighboring characters sometimes touch or overlap slightly
    lookup_table = list(range(256)) # library default boosts faint edges to full black, which thickens strokes

    def _draw_character(self, c, draw, color):
        """Like the library's version, but without cropping each character top and bottom.
        That made the warp stretch every letter to full height, so lowercase looked like capitals."""
        font = random.choice(self.truefonts)
        _, _, w, h = draw.multiline_textbbox((1, 1), c, font=font)
        w, h = int(w), int(h)
        im = Image.new("RGBA", (w, h))
        ImageDraw.Draw(im).text((0, 0), c, font=font, fill=color)
        im = im.rotate(random.uniform(*self.character_rotate), Image.BILINEAR, expand=True).resize((w, h))
        left, _, right, _ = im.getbbox()       # trim empty space at the sides so letters sit close like the real ones
        return im.crop((max(0, left - 1), 0, min(w, right + 1), h))

    def generate_image(self, chars):
        # The library masks each character by its brightness, so draw white text on black. No noise dots are added.
        img = self.create_captcha_image(chars, color=(255, 255, 255, 255), background=(0, 0, 0)).convert("L")
        img = self.squeeze_and_shift(img)
        img = self.rough_edges(img)   # also flips to black text on white
        img = self.fur(img)
        img = ImageChops.darker(img, self.lines())
        # gray-to-white background: multiplying keeps black text black and turns white into the gradient
        return ImageChops.multiply(img, self.gradient())

    @staticmethod
    def squeeze_and_shift(img):
        """Match where the text sits in the real images: the word is 108-124 px wide (real words end
        around x = 127-149), letters are a bit shorter than this font (squashed to 90% height,
        keeping the same middle), and the text starts 20-28 px in from the left."""
        box = img.getbbox()
        text = img.crop(box)
        squashed = int(text.height * 0.9)
        text = text.resize((random.randint(108, 124), squashed), Image.BILINEAR)
        out = Image.new("L", img.size, 0)
        out.paste(text, (random.randint(20, 28), box[1] + (box[3] - box[1] - squashed) // 2))
        return out

    @staticmethod
    def rough_edges(img):
        """Real strokes have soft, slightly uneven edges and are about 5.3 px thick.
        Blur a little, then fade the edge in over a short range with a slightly random cutoff.
        Returns black text on white."""
        a = np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32) / 255
        cut = 0.7 + 0.15 * (np.random.rand(*a.shape) - 0.5)
        ink = np.clip((a - cut) / 0.45 + 0.5, 0, 1)        # soft edge instead of a hard black/white step
        return Image.fromarray((255 - ink * 255).astype(np.uint8))

    @staticmethod
    def jitter(a, amount, copies):
        """Average of `copies` versions of `a`, where every pixel is taken from a random spot up to
        `amount` pixels away along a diagonal (same distance left/right as up/down). Shuffling along
        a diagonal gives the short slanted scratches seen in the real images."""
        h, w = a.shape
        pad = np.pad(a, amount, constant_values=255)
        rows, cols = np.arange(h)[:, None], np.arange(w)[None, :]
        out = []
        for _ in range(copies):
            d = np.random.randint(-amount, amount + 1, a.shape)
            out.append(pad[amount + rows + d, amount + cols + d])
        return np.mean(out, axis=0)

    @staticmethod
    def fur(img):
        """Across the whole dataset, the letters around x = 65-120 px (usually the 3rd and 4th
        characters) look scratchy. Up close, each letter keeps a solid dark core, and short dark
        slanted scratches fade out over about 3-4 px around it.

        Rebuilt in two layers:
        - inner: every pixel taken from up to 2 px away along a diagonal (2 copies averaged), but
          never much lighter than the original, so the middle of each stroke stays dark
        - outer: the same with up to 3 px, at 85% strength, for the darker scratchy fuzz around it
        The effect ramps up over 20 px from a random start between x = 55 and 75, then eases off to
        40% further right, matching where the fuzzy pixels sit in the real images."""
        a = np.asarray(img, dtype=np.float32)
        x = np.arange(a.shape[1])
        start = random.uniform(55, 75)
        rise = np.clip((x - start) / 20, 0, 1)
        fall = np.clip(1 - (x - start - 50) / 20 * 0.6, 0.4, 1)
        ramp = np.minimum(rise, fall)[None, :]

        inner = np.minimum(DatasetStyleCaptcha.jitter(a, 2, 2), a + 60)
        outer = 255 - (255 - DatasetStyleCaptcha.jitter(a, 3, 2)) * 0.85
        fuzzy = np.minimum(inner, outer)
        return Image.fromarray((a * (1 - ramp) + fuzzy * ramp).astype(np.uint8))

    def lines(self):
        """White image with the noise strokes on it. In every real image the strokes start at exactly
        x = 18 and the long one ends at exactly x = 181. Each image has the long line plus one short
        hooked stroke, both starting at x = 18. The strokes are about 4 px thick at the start and thin
        down to a 1 px black core with a half-gray pixel on each side, and the last part of the long
        line is straight with a gentle slope."""
        h = self._height

        # long line: a few straight pieces from x = 18 to x = 181
        y0 = random.uniform(6, h - 6)
        x1, y1 = random.uniform(28, 55), np.clip(y0 + random.uniform(-18, 18), 6, h - 6)
        x2, y2 = random.uniform(95, 145), random.uniform(8, h - 6)
        y3 = np.clip(y2 + random.uniform(-0.33, 0.33) * (181 - x2), 2, h - 3)
        long_line = [(19, y0), (x1, y1), (x2, y2), (181, y3)]

        # short hook: one or two short pieces starting at x = 18
        ya = random.uniform(5, h - 5)
        xb = random.uniform(26, 45)
        yb = np.clip(ya + random.choice([-1, 1]) * random.uniform(8, 22), 0, h - 1)
        hook = [(19, ya), (xb, yb)]
        if random.random() < 0.6:
            hook.append((xb + random.uniform(-6, 12), np.clip(yb + random.uniform(-15, 15), 0, h - 1)))

        # smooth strokes: draw 4x bigger and shrink, which gives soft, even edges
        scale = 4
        big = Image.new("L", (self._width * scale, self._height * scale), 255)
        big_draw = ImageDraw.Draw(big)
        grow = lambda pts: [((x + 0.5) * scale, (y - 0.1) * scale) for x, y in pts]
        self.tapered_stroke(big_draw, grow(long_line), 4 * scale, 1.7 * scale)
        self.tapered_stroke(big_draw, grow(hook), 4 * scale, 3 * scale)
        img = big.resize((self._width, self._height), Image.BOX)

        # a sharp 1 px black core down the middle, like the real lines
        draw = ImageDraw.Draw(img)
        self.tapered_stroke(draw, long_line, 3, 1)
        self.tapered_stroke(draw, hook, 3, 2)
        return img

    @staticmethod
    def tapered_stroke(draw, points, start_width, end_width, fill=0):
        """Draw a line through `points` whose width shrinks smoothly from start_width to end_width."""
        pts = np.array(points, dtype=float)
        pieces = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total = pieces.sum()
        done = 0.0
        for (a, b), length in zip(zip(pts[:-1], pts[1:]), pieces):
            steps = max(1, int(length / 2))
            for k in range(steps):
                p = a + (b - a) * k / steps
                q = a + (b - a) * (k + 1) / steps
                t = (done + length * (k + 0.5) / steps) / total
                width = max(1, round(start_width + (end_width - start_width) * t))
                draw.line([tuple(p), tuple(q)], fill=fill, width=width)
            done += length

    @staticmethod
    def gradient():
        """Background that fades from gray (~193) on the left to white (~252) on the right, like the real images."""
        row = np.linspace(193, 252, WIDTH) + random.uniform(-6, 6)
        return Image.fromarray(np.clip(np.tile(row, (HEIGHT, 1)), 0, 255).astype(np.uint8))


default_generator = ImageCaptcha(width=WIDTH, height=HEIGHT)
tuned_generator = DatasetStyleCaptcha(width=WIDTH, height=HEIGHT, fonts=[FONT], font_sizes=(42, 44, 46))

def make_captcha(text, out_dir, generator=tuned_generator):
    """Generate one CAPTCHA for `text` and save it as <text>.png in the same format as the dataset."""
    img = generator.generate_image(text).convert("L").convert("RGBA")  # grayscale, stored as RGBA like the real PNGs
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{text}.png"
    img.save(path)
    return path

def random_label():
    return "".join(random.choice(CHARS) for _ in range(5))
