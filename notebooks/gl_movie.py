"""True-colour movie of a Greenland ROI's cloud-free Landsat overpasses, one per spring-summer.

Frames are the overpasses that ``gl_classify.py`` finds at least MIN_CLEAR
clear over the cells it can judge, shown whole at 30 m (the ROI box, without
the stack's padding).  Every frame has the same stretch -- TOA reflectance over
sin(sun elevation), so brightness does not follow the sun through the season
-- and broad patches of cells the classifier still calls cloudy are veiled.  Cells it cannot
judge (the fjord; the smooth snow plateau) are left as they are.

Run from notebooks/, after gl_classify.py:

    python gl_movie.py Umiamako [--min-clear 0.75] [--fps 2]

Writes results/<roi>/movie_<season>.mp4 (gitignored) and frames_<season>.csv,
the overpasses in each, and the same for all seasons in one: movie_<first>-<last>.mp4.
Each season opens on a silent-film title card (TITLE_SECONDS long) naming the year.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import gl_stack as gs

MIN_CLEAR = 0.75     # share of the judged cells an overpass needs to be a frame
LO, HI = 0.02, 1.05  # reflectance mapped to black and white ...
GAMMA = 0.6          # ... through this gamma, which keeps rock and bare ice readable beside snow
VEIL = 0.45          # weight of the grey veil over cloudy cells ...
MIN_PATCH_KM2 = 10.0 # ... in patches at least this big after an opening: on clear days the test still flags
                     # scattered cells where the surface changed (melting trunk, Rink's crevasses), cloud is broad
POINT = (-258956.0, -1980614.0)    # the user's point, 71 42'41"N 52 26'56"W, at the terminus
FONT = Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
SERIF, SERIF_IT = FONT.with_name("STIXGeneral.ttf"), FONT.with_name("STIXGeneralItalic.ttf")
FLEURON = FONT.with_name("DejaVuSans.ttf")          # the only bundled face with the dingbats
TITLE_SECONDS = 3.0  # each season opens on a silent-film intertitle held this long
CREAM = (238, 229, 205)


def frame_window(name: str):
    """Rows and columns of the stack grid that the ROI box covers."""
    _, T, _ = gs.grid(name)
    x0, y0, x1, y1 = gs.polygon(name).bounds
    c0, r0 = ~T * (x0, y1)
    c1, r1 = ~T * (x1, y0)
    r0, c0 = int(round(r0)), int(round(c0))
    h, w = (int(round(r1)) - r0) // 2 * 2, (int(round(c1)) - c0) // 2 * 2        # even, for H.264
    return slice(r0, r0 + h), slice(c0, c0 + w)


def cloud_veil(name: str, cloudy_cells):
    """Per-pixel veil weight (0..1) over the broad cloudy patches, with soft edges."""
    from rasterio.warp import Resampling, reproject
    from scipy import ndimage as ndi
    m = ndi.binary_opening(cloudy_cells, iterations=2)
    lab, n = ndi.label(m)
    if n:
        area = ndi.sum(m, lab, np.arange(1, n + 1)) * (gs.RES * gs.DEC / 1e3) ** 2
        cloudy_cells = np.isin(lab, 1 + np.flatnonzero(area >= MIN_PATCH_KM2))
    else:
        cloudy_cells = m
    _, T, shp = gs.grid(name)
    out = np.zeros(shp, "float32")
    reproject(cloudy_cells.astype("float32"), out, src_transform=gs.cell_transform(name), src_crs=gs.EPSG,
              dst_transform=T, dst_crs=gs.EPSG, resampling=Resampling.bilinear)
    return out


def render(name: str, key: str, cloudy_cells, label: str):
    """One RGB uint8 frame."""
    from PIL import Image, ImageDraw, ImageFont
    rows, cols = frame_window(name)
    with np.load(gs.cache_dir(name) / (key.replace(" ", "_") + ".npz")) as z:
        rgb = z["rgb"][:, rows, cols].astype("float32") / 1e4
    valid = (rgb > 0).all(0)
    v = np.clip((rgb - LO) / (HI - LO), 0, 1) ** GAMMA
    veil = cloud_veil(name, cloudy_cells)[rows, cols] * VEIL
    v = v * (1 - veil) + 0.5 * veil
    v[:, ~valid] = 0
    img = Image.fromarray((np.moveaxis(v, 0, -1) * 255).astype("uint8"))
    d = ImageDraw.Draw(img)
    u = img.width / 1000                          # text and marks scale with the frame
    font = ImageFont.truetype(str(FONT), round(22 * u))
    small = ImageFont.truetype(str(FONT), round(16 * u))
    d.rectangle([0, 0, img.width, round(32 * u)], fill=(0, 0, 0))
    d.text((round(8 * u), round(4 * u)), label, font=font, fill=(255, 255, 255))
    # 10 km scale bar, bottom right (the point sits near the bottom left of the front frame)
    _, T, _ = gs.grid(name)
    px = int(10_000 / gs.RES)
    x, y = img.width - px - round(15 * u), img.height - round(20 * u)
    d.rectangle([x, y, x + px, y + round(6 * u)], fill=(255, 255, 255), outline=(0, 0, 0))
    d.text((x, y - round(22 * u)), "10 km", font=small, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    # the user's point
    c, r = ~T * POINT
    r, c = r - rows.start, c - cols.start
    d.ellipse([c - 12, r - 12, c + 12, r + 12], outline=(255, 210, 0), width=4)
    return np.asarray(img)


def title_card(size, season: int, n_frames: int, sensors: str, seed: int = 0):
    """A silent-film intertitle for a season: cream serif on black inside a ruled, ornamented border.

    The grain is fixed per season (fresh grain every frame costs ~0.45 MB a frame in H.264);
    each *seed* gets its own flicker, dust specks and scratch, so a card held for several
    frames still shimmers like projected film.
    """
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    w, h = size
    u = min(w, h) / 1000
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (w, h), (8, 7, 6))
    d = ImageDraw.Draw(img)
    ink = CREAM
    # double-ruled border with stepped art-deco corners and diamonds
    for inset, width in ((60, 4), (76, 1)):
        i = round(inset * u)
        d.rectangle([i, i, w - 1 - i, h - 1 - i], outline=ink, width=max(1, round(width * u)))
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        cx = round(76 * u) if sx > 0 else w - 1 - round(76 * u)
        cy = round(76 * u) if sy > 0 else h - 1 - round(76 * u)
        for k, L in ((1, 70), (2, 44), (3, 22)):
            o = round((8 + 8 * k) * u)
            d.line([cx + sx * o, cy + sy * o, cx + sx * (o + round(L * u)), cy + sy * o], fill=ink,
                   width=max(1, round(u)))
            d.line([cx + sx * o, cy + sy * o, cx + sx * o, cy + sy * (o + round(L * u))], fill=ink,
                   width=max(1, round(u)))
        r = round(9 * u)
        dx, dy = cx + sx * round(8 * u), cy + sy * round(8 * u)
        d.polygon([(dx, dy - r), (dx + r, dy), (dx, dy + r), (dx - r, dy)], fill=ink)

    def text(y, s, font, spacing=0.0):
        """Centred, optionally letter-spaced text with its middle at height y."""
        if not spacing:
            d.text((w / 2, y), s, font=font, fill=ink, anchor="mm")
            return
        widths = [d.textlength(ch, font=font) for ch in s]
        x = w / 2 - (sum(widths) + spacing * (len(s) - 1)) / 2
        for ch, cw in zip(s, widths):
            d.text((x, y), ch, font=font, fill=ink, anchor="lm")
            x += cw + spacing

    def rule(y, half):
        """A centred rule broken by a fleuron."""
        gap = round(34 * u)
        d.line([w / 2 - half, y, w / 2 - gap, y], fill=ink, width=max(1, round(2 * u)))
        d.line([w / 2 + gap, y, w / 2 + half, y], fill=ink, width=max(1, round(2 * u)))
        for x in (w / 2 - half, w / 2 + half):
            r = round(5 * u)
            d.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], fill=ink)
        d.text((w / 2, y), "\u2766", font=ImageFont.truetype(str(FLEURON), round(40 * u)), fill=ink, anchor="mm")

    text(h * 0.27, "UMIAMAKO GLACIER", ImageFont.truetype(str(SERIF), round(44 * u)), spacing=round(9 * u))
    rule(h * 0.345, round(230 * u))
    text(h * 0.50, str(season), ImageFont.truetype(str(SERIF), round(230 * u)), spacing=round(14 * u))
    text(h * 0.655, "Spring & Summer", ImageFont.truetype(str(SERIF_IT), round(62 * u)))
    rule(h * 0.73, round(160 * u))
    text(h * 0.79, f"{sensors}  \u00b7  {n_frames} clear views", ImageFont.truetype(str(SERIF_IT), round(30 * u)))
    # film: a soft glow on the letters, vignette, flicker, grain, dust
    img = Image.blend(img, img.filter(ImageFilter.GaussianBlur(2.2 * u)), 0.35)
    a = np.asarray(img).astype("float32")
    yy, xx = np.mgrid[0:h, 0:w]
    rad = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    a *= (1 - 0.35 * np.clip(rad - 0.55, 0, None) ** 1.5)[..., None] * rng.uniform(0.93, 1.03)
    g = np.random.default_rng(season).normal(0, 7, ((h + 2) // 3, (w + 2) // 3))    # clumpy 3-pixel grain
    a += np.kron(g, np.ones((3, 3)))[:h, :w, None]
    for _ in range(rng.integers(0, 3)):
        x, y, r = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h, rng.uniform(1, 3) * u
        a[(xx - x) ** 2 + (yy - y) ** 2 < r * r] = rng.choice([20, 200])
    if rng.random() < 0.5:                                      # a faint vertical scratch
        x = int(rng.uniform(0.1, 0.9) * w)
        a[:, x:x + max(1, round(u))] += 25
    return np.clip(a, 0, 255).astype("uint8")


def sensors_of(keys) -> str:
    """'Landsat 8' or 'Landsat 8 & 9' for overpass keys like 'LC08 2022-04-16 p013'."""
    n = sorted({k[3] for k in keys})
    return "Landsat " + " & ".join(n)


class Movie:
    """An H.264 file opened on its first frame."""

    def __init__(self, f: Path, fps: float):
        self.f, self.fps, self.writer = f, fps, None

    def send(self, img):
        import imageio_ffmpeg
        if self.writer is None:
            self.writer = imageio_ffmpeg.write_frames(str(self.f), (img.shape[1], img.shape[0]), fps=self.fps,
                                                      quality=8, macro_block_size=2)
            self.writer.send(None)
        self.writer.send(np.ascontiguousarray(img))

    def close(self):
        if self.writer is not None:
            self.writer.close()
        return f"{self.f} ({self.f.stat().st_size / 1e6:.1f} MB)" if self.f.exists() else "no frames"


def main(name: str, min_clear: float, fps: float):
    """One movie per season, and one of all the seasons' frames in date order."""
    out = gs.RESULTS / name.lower()
    summ = pd.read_csv(out / "summary.csv")
    summ["date"] = pd.to_datetime(summ.date, utc=True, format="ISO8601")
    c = np.load(out / "classify.npz")
    keys = list(c["keys"])
    thr = c["threshold"]
    csv_cols = ["key", "date", "path", "sun_el", "clear_share", "catalog_cc"]   # not `cols`: frame_window's below
    seasons = sorted(summ.season.unique())
    span = f"{seasons[0]}-{seasons[-1]}"
    every = Movie(out / f"movie_{span}.mp4", fps)
    for season, s in summ.groupby("season"):
        pick = s[s.clear_share >= min_clear].sort_values("date")
        pick[csv_cols].to_csv(out / f"frames_{season}.csv", index=False, float_format="%.3f")
        movie = Movie(out / f"movie_{season}.mp4", fps)
        if len(pick):
            rows, cols = frame_window(name)
            size = (cols.stop - cols.start, rows.stop - rows.start)
            for k in range(max(1, round(TITLE_SECONDS * fps))):
                card = title_card(size, season, len(pick), sensors_of(pick.key), seed=1000 * season + k)
                movie.send(card)
                every.send(card)
        for r in pick.itertuples():
            dep = c["departure"][keys.index(r.key)]
            cloudy = np.isfinite(dep) & (dep >= thr[keys.index(r.key)])
            label = (f"{r.date:%Y-%m-%d}  {r.key[:4].replace('LC0', 'Landsat ')}  path {r.path}  "
                     f"sun {r.sun_el:.0f}\u00b0  clear {r.clear_share:.0%}")
            img = render(name, r.key, cloudy, label)
            movie.send(img)
            every.send(img)
        print(f"{season}: {len(pick)} of {len(s)} overpasses -> {movie.close()}", flush=True)
    pick = summ[summ.clear_share >= min_clear].sort_values("date")
    pick[csv_cols].to_csv(out / f"frames_{span}.csv", index=False, float_format="%.3f")
    print(f"{span}: {len(pick)} of {len(summ)} overpasses -> {every.close()}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", nargs="?", default="Umiamako")
    ap.add_argument("--min-clear", type=float, default=MIN_CLEAR)
    ap.add_argument("--fps", type=float, default=2.0)
    a = ap.parse_args()
    main(a.name, a.min_clear, a.fps)
