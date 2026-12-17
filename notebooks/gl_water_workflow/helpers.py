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


# A small file that is always in the requester-pays Landsat archive, read to prove access to it.
LANDSAT_PROBE = ("/vsis3/usgs-landsat/collection02/level-1/standard/oli-tirs/2023/081/235/"
                 "LC08_L1GT_081235_20230720_20230803_02_T2/LC08_L1GT_081235_20230720_20230803_02_T2_stac.json")


def check_setup(seasons=None) -> None:
    """Fail in seconds, not half an hour into the download, if something the run needs is missing.

    Checks that the package imports, that the requester-pays Landsat archive can be read, that
    NSIDC will issue S3 credentials (for the GRIMP sea mask), and -- if any season is past the
    last annual GRIMP mosaic -- that the ATL14/15 ice mask has been downloaded.  SETUP.md, at the
    top of the repository, says how to fix each.
    """
    import importlib.util
    import time

    import gl_classify as gc
    import gl_grimp as gg

    missing = []

    def report(what, ok, detail=""):
        print(f"  {'ok     ' if ok else 'MISSING'}  {what}{' -- ' + detail if detail else ''}")
        if not ok:
            missing.append(what)

    ok = importlib.util.find_spec("cloudFreeImages") is not None
    report("the cloudFreeImages package", ok,
           "" if ok else 'from the repository root: python -m pip install --user -e ".[download,viz]", '
                         "then restart the kernel")

    t0 = time.time()
    try:
        ok = gs._vsi_bytes(LANDSAT_PROBE) is not None
    except Exception:
        ok = False
    report("the Landsat archive on S3 (requester pays)", ok,
           f"{time.time() - t0:.1f} s" if ok else "needs AWS credentials; on MAAP the workspace role "
                                                  "provides them, elsewhere set AWS_PROFILE or keys")
    try:
        gg._credentials()
        report("NSIDC S3 credentials, for the sea mask", True)
    except Exception as exc:
        report("NSIDC S3 credentials, for the sea mask", False, str(exc).splitlines()[0])

    late = [y for y in (seasons or gs.SEASONS) if gg.granules("annual", f"{y}-06-01", f"{y}-06-02").empty]
    if late:
        report(f"the ATL14/15 ice mask, for the seasons GRIMP does not cover ({', '.join(map(str, late))})",
               gc.ICE_MASK.exists(),
               "" if gc.ICE_MASK.exists() else
               f"in a terminal: wget -P {gc.ICE_MASK.parent} {gc.ICE_MASK_URL}/files/{gc.ICE_MASK.name}")
    if missing:
        raise RuntimeError(f"{len(missing)} thing(s) missing: fix the lines marked MISSING above "
                           "(SETUP.md has the details), then re-run this cell")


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
