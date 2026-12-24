"""Weaves the cloth on the table: a small picture that the page repeats in every direction.

    python art/cloth.py    # needs only numpy, scipy and Pillow

A photograph of real cloth would show a seam where it repeats. This one does not, because it has
a whole number of threads, and because everything wraps around from one edge to the other.
"""

import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE = 512  # pixels
WARP, WEFT = 128, 150  # threads side by side, and from top to bottom
COLOR = 68, 75, 77  # the same as --table in page.css

rng = np.random.default_rng(3)


def soft_noise(blur):
    """Random numbers that change slowly from one pixel to the next."""
    noise = gaussian_filter(rng.normal(size=(SIZE, SIZE)), blur, mode="wrap")
    return noise / noise.std()


# Where each pixel is, counted in threads. The noise is there because no thread is quite straight.
y, x = np.mgrid[:SIZE, :SIZE]
across = (x + 1.6 * soft_noise(9)) * WARP / SIZE % WARP
down = (y + 1.6 * soft_noise(9)) * WEFT / SIZE % WEFT
column, row = across.astype(int), down.astype(int)

# The two directions take turns on top. A thread is round, so its middle catches the most light.
warp_on_top = (column + row) % 2 == 0
light = 0.78 + 0.22 * np.sin(np.pi * np.where(warp_on_top, across, down) % np.pi)
# No two threads took the dye in quite the same way.
dye = np.where(warp_on_top, rng.normal(1, 0.04, WARP)[column], rng.normal(1, 0.04, WEFT)[row])

cloth = light * dye + 0.035 * soft_noise(0.7)
picture = cloth[..., None] / cloth.mean() * COLOR
Image.fromarray(picture.clip(0, 255).astype(np.uint8)).save(
    os.path.join(ROOT, "src", "play", "frontend", "pictures", "cloth.webp"), quality=55, method=6)
