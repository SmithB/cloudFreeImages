"""Display helpers for ``gl_water_workflow.ipynb``.

Only presentation lives here, so that the notebook's own cells stay short enough to read:
a table printer that will not show a column without first saying what the column means, and
two image helpers that use the same brightness scaling as the movie frames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import gl_movie as gm
import gl_stack as gs


def show_table(df: pd.DataFrame, meaning: dict[str, str], caption: str = "",
               rows: int | None = None, float_fmt: str = "{:.3f}") -> None:
    """Print *df*, restricted to the columns of *meaning*, above a definition of each column.

    *meaning* maps a column name to what it holds, **including its unit or its scaling**; a
    column missing from *meaning* is not shown, which is deliberate -- it forces every number
    on screen to have been explained.
    """
    from IPython.display import Markdown, display

    missing = [c for c in meaning if c not in df.columns]
    if missing:
        raise KeyError(f"not in the table: {missing}")
    out = df[list(meaning)]
    if rows is not None and len(out) > rows:
        caption = f"{caption} (first {rows} of {len(out)} rows)" if caption else \
                  f"first {rows} of {len(out)} rows"
        out = out.head(rows)
    if caption:
        display(Markdown(f"**{caption}**"))
    display(out.style.format(float_fmt, subset=out.select_dtypes("number").columns)
            .hide(axis="index"))
    display(Markdown("\n".join(f"- `{c}` — {m}" for c, m in meaning.items())))


def frame(name: str, key: str, veil: np.ndarray | None = None) -> np.ndarray:
    """One cached pass as a displayable (ny, nx, 3) array, 0 = black and 1 = white.

    The brightness scaling is the movies': reflectance (already divided by the sine of the sun
    elevation when it was cached) is mapped from ``gl_movie.LO`` to ``gl_movie.HI`` through a
    gamma of ``gl_movie.GAMMA``, which keeps dark rock and bright snow readable in one picture.
    Pixels outside the imaged area are black.  If *veil* is given (a 0-1 weight per pixel), the
    pixels under it are mixed towards grey, as in the movie frames.
    """
    rows, cols = gm.frame_window(name)
    with np.load(gs.cache_dir(name) / (key.replace(" ", "_") + ".npz")) as z:
        rgb = z["rgb"][:, rows, cols].astype("float32") / 1e4
    valid = (rgb > 0).all(0)
    v = np.clip((rgb - gm.LO) / (gm.HI - gm.LO), 0, 1) ** gm.GAMMA
    if veil is not None:
        w = veil[rows, cols] * gm.VEIL
        v = v * (1 - w) + 0.5 * w
    v[:, ~valid] = 0
    return np.moveaxis(v, 0, -1)


def extent_km(name: str) -> list[float]:
    """``[left, right, bottom, top]`` of the displayed area in km, for matplotlib's *extent*."""
    rows, cols = gm.frame_window(name)
    _, T, _ = gs.grid(name)
    x0, y0 = T * (cols.start, rows.stop)
    x1, y1 = T * (cols.stop, rows.start)
    return [x0 / 1e3, x1 / 1e3, y0 / 1e3, y1 / 1e3]


def outline(ax, mask: np.ndarray, extent, colour="#d8742f", lw=1.0) -> None:
    """Draw the boundary of a boolean mask on *ax*, without filling it."""
    ax.contour(mask.astype("float32"), levels=[0.5], colors=[colour], linewidths=lw,
               extent=extent, origin="upper")
