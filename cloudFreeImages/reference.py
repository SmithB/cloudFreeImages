"""Reference velocity fields from the ITS_LIVE annual composites.

Judging whether a feature-tracking result is credible needs something to
compare it against.  The ITS_LIVE composites provide, on exactly the same
120 m grid as the datacubes, an annual mean velocity for each year plus a
climatological fit (``vx0``/``vy0``) and its seasonal amplitude.  Those are
small — one chunk per year per variable — so the whole stack for an ROI is
cheap to hold in memory.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .catalog import CubeRef

logger = logging.getLogger(__name__)

_COMPOSITE_VARS = ("vx", "vy", "vx0", "vy0", "v0", "vx_amp", "vy_amp")


@dataclass
class Reference:
    """Reference velocity for one window of one composite tile.

    Attributes
    ----------
    years:
        Year of each annual layer.
    vx, vy:
        ``(n_years, ny, nx)`` annual mean velocity, m/yr.
    vx0, vy0, v0:
        Climatological velocity and its magnitude, m/yr.  Used wherever an
        annual layer is missing.
    amp:
        Magnitude of the seasonal amplitude, m/yr; widens the tolerance
        where velocity genuinely swings within a year.
    """

    years: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    vx0: np.ndarray
    vy0: np.ndarray
    v0: np.ndarray
    amp: np.ndarray

    @classmethod
    def load(cls, ref: CubeRef, xs: slice, ys: slice) -> "Reference":
        from .cube import _open_zarr

        if not ref.composite_path:
            raise ValueError(f"No velocity composite published for {ref.name}")
        ds = _open_zarr(ref.composite_path)
        sub = ds[list(_COMPOSITE_VARS)].isel(y=ys, x=xs).load()
        amp = np.hypot(np.nan_to_num(sub["vx_amp"].values),
                       np.nan_to_num(sub["vy_amp"].values))
        return cls(
            years=pd.to_datetime(sub["time"].values).year.values,
            vx=sub["vx"].values, vy=sub["vy"].values,
            vx0=sub["vx0"].values, vy0=sub["vy0"].values,
            v0=sub["v0"].values, amp=amp,
        )

    def for_year(self, year: int) -> tuple[np.ndarray, np.ndarray]:
        """Annual mean velocity for *year*, with the climatology filling gaps.

        Falls back to the nearest available year when *year* is outside the
        composite's range.
        """
        k = int(np.argmin(np.abs(self.years - year)))
        vx = np.where(np.isfinite(self.vx[k]), self.vx[k], self.vx0)
        vy = np.where(np.isfinite(self.vy[k]), self.vy[k], self.vy0)
        return vx, vy

    @property
    def defined(self) -> np.ndarray:
        """Pixels where a reference velocity exists at all."""
        return np.isfinite(self.v0)
