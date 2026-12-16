"""Where the sun was: elevation and azimuth, to the accuracy the scene metadata claims.

Illumination has to be taken out of every texture measurement before images taken at
different times of year can be compared, and the correction is fitted against the sun's
elevation (:func:`log_cot`, and ``fftcloud.OffsetModel``).  So the elevation itself has to be
right: it is an input to the model, not an output, and an error in it is absorbed as a bias in
the fit rather than showing up as scatter.

:func:`sun_position` implements the NOAA solar calculator (Meeus, *Astronomical Algorithms*),
and agrees with the angles USGS records in a scene's MTL to a few hundredths of a degree —
which is as close as the question is defined, since the MTL's value is for the scene centre and
a Landsat scene is 180 km across.  Both are *geometric* positions, with no correction for
atmospheric refraction; near the horizon refraction lifts the apparent sun by about half a
degree, so neither number is where the sun looks to be at a 6 degree elevation.

:func:`solar_elevation_fourier` is a shorter series that the project used first.  It is kept
because results computed with it exist, and because it is a fair approximation — but its
declination is wrong by up to a third of a degree in the southern summer, which is a systematic
error with the sign of the season, not noise.  Prefer :func:`sun_position`.
"""
from __future__ import annotations

import numpy as np

__all__ = ["sun_position", "solar_elevation", "solar_elevation_fourier", "grid_north", "log_cot"]


def _lonlat(x: float, y: float, crs: int) -> tuple[float, float]:
    if crs == 4326:
        return float(x), float(y)
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y)
    return float(lon), float(lat)


def _times(t_utc):
    """``(DatetimeIndex, hours_utc, julian_centuries, was_scalar)``."""
    import pandas as pd
    scalar = np.ndim(t_utc) == 0
    t = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(t_utc), utc=True))
    hr = np.asarray(t.hour + t.minute / 60 + (t.second + t.microsecond / 1e6) / 3600, dtype=float)
    jc = (np.asarray(t.tz_convert(None).to_julian_date(), dtype=float) - 2451545.0) / 36525.0
    return t, hr, jc, scalar


def sun_position(t_utc, x: float, y: float, crs: int = 3031):
    """``(elevation, azimuth)`` in degrees at the point (*x*, *y*) of *crs*, at time(s) *t_utc*.

    Elevation is above the horizon, azimuth is clockwise from true north, and both are
    geometric — no refraction, matching what a Landsat MTL reports.  Scalars in, scalars out;
    an array of times in, a pair of arrays out.  The point is one location: pass the ROI's
    centroid, not a grid.

    >>> round(sun_position("2022-01-23 15:35:16", -112.206258, -74.673535, crs=4326)[0], 2)
    26.03
    """
    lon, lat = _lonlat(x, y, crs)
    _, hr, jc, scalar = _times(t_utc)
    rad = np.radians

    l0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360          # geometric mean longitude
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)                   # mean anomaly
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)              # orbital eccentricity
    c = (np.sin(rad(m)) * (1.914602 - jc * (0.004817 + 0.000014 * jc))    # equation of the centre
         + np.sin(rad(2 * m)) * (0.019993 - 0.000101 * jc)
         + np.sin(rad(3 * m)) * 0.000289)
    om = 125.04 - 1934.136 * jc                                           # lunar node, for nutation
    lam = l0 + c - 0.00569 - 0.00478 * np.sin(rad(om))                    # apparent longitude
    eps = (23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
           + 0.00256 * np.cos(rad(om)))                                   # obliquity of the ecliptic
    dec = np.arcsin(np.sin(rad(eps)) * np.sin(rad(lam)))                  # declination

    yy = np.tan(rad(eps / 2)) ** 2
    eqt = 4 * np.degrees(yy * np.sin(2 * rad(l0)) - 2 * e * np.sin(rad(m))
                         + 4 * e * yy * np.sin(rad(m)) * np.cos(2 * rad(l0))
                         - 0.5 * yy ** 2 * np.sin(4 * rad(l0))
                         - 1.25 * e ** 2 * np.sin(2 * rad(m)))            # equation of time, minutes

    ha = np.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)                  # hour angle
    la = np.radians(lat)
    el = np.degrees(np.arcsin(np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha),
                                      -1, 1)))
    az = (np.degrees(np.arctan2(np.sin(ha),
                                np.cos(ha) * np.sin(la) - np.tan(dec) * np.cos(la))) + 180) % 360
    return (float(el[0]), float(az[0])) if scalar else (el, az)


def solar_elevation(t_utc, x: float, y: float, crs: int = 3031):
    """Solar elevation in degrees at (*x*, *y*) of *crs*; :func:`sun_position` without the azimuth."""
    el, _ = sun_position(t_utc, x, y, crs)
    return el


def solar_elevation_fourier(t_utc, x: float, y: float, crs: int = 3031):
    """Solar elevation (deg) from the short Fourier series the project used before.

    Kept so that results computed with it can be reproduced.  Its declination term is the weak
    part: over the Antarctic summer it reads 0.05-0.33 deg below what the scene metadata says,
    one bias per overpass rather than scatter.  Use :func:`solar_elevation` for new work.
    """
    lon, lat = _lonlat(x, y, crs)
    t, hr, _, scalar = _times(t_utc)
    doy = np.asarray(t.dayofyear, dtype=float)
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    el = np.degrees(np.arcsin(np.clip(cz, -1, 1)))
    return float(el[0]) if scalar else el


def grid_north(x: float, y: float, crs: int = 3031) -> float:
    """Clockwise angle in degrees from the grid's +y axis to true north at (*x*, *y*).

    Add it to a true azimuth to get one measured from the top of the map, which is what a
    hillshade needs.  In a polar stereographic projection this is the longitude away from the
    central meridian, and it is tens of degrees, not a rounding error.
    """
    from pyproj import Transformer
    to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
    to_xy = Transformer.from_crs(4326, crs, always_xy=True)
    lon, lat = to_ll.transform(x, y)
    xn, yn = to_xy.transform(lon, lat + 1e-4)
    xe, ye = to_xy.transform(lon + 1e-4, lat)
    north = np.degrees(np.arctan2(xn - x, yn - y))
    east = np.degrees(np.arctan2(xe - x, ye - y))
    if abs(((east - north) % 360) - 90) > 0.5:                  # the map must not be mirrored
        raise ValueError(f"east is {(east - north) % 360:.1f} deg clockwise of north on this grid, not 90")
    return float(north % 360)


def log_cot(sun_el):
    """``log10(cot(elevation))``: the variable surface shading follows, and what offsets are fitted against.

    It grows without bound as the sun sets, which is the point — the shadows do too.  A sun at
    or below the horizon has no shading to describe, and gives NaN rather than a warning and a
    nonsense number: an inventory covering a whole year contains such rows, and they are
    dropped by the usability rule, not by this.
    """
    el = np.asarray(sun_el, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(el > 0, np.log10(1 / np.tan(np.radians(np.where(el > 0, el, np.nan)))), np.nan)
    return float(out) if np.ndim(sun_el) == 0 else out
