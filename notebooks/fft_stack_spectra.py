"""Octave-band FFT spectra (surfStats scale_map_fft2 geometry) of every 60 m image.

N_LW = 16 px: bands of 120-240, 240-480, 480-960 and 960-1920 m wavelength,
1.92 km windows, output every 480 m.  Writes results/spectral_fft/spectra.npz.

Run from notebooks/:  python fft_stack_spectra.py
"""
import glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from cloudFreeImages.fftspectra import band_power, output_transform

N_LW = 16
OUT = Path("results/spectral_fft/spectra.npz")


def one(path):
    with rasterio.open(path) as src:
        img = src.read(1).astype("float32")
        T = src.transform
    P, g = band_power(img, N_LW, take_log=True, nodata=0)
    # brightness (mean log10 DN) on the same windows, for later diagnostics
    return path, P, np.isfinite(img).mean(), T, g


if __name__ == "__main__":
    files = sorted(glob.glob("downloads/fft_stack/*_B04_60m.tif"))
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(one, files))
    names = [Path(p).name.replace("_B04_60m.tif", "").replace("_", " ") for p, *_ in res]
    dates = pd.to_datetime([n.split()[1] for n in names], format="%Y%m%dT%H")
    T, g = res[0][3], res[0][4]
    To = output_transform(T, g)
    np.savez_compressed(OUT, P=np.stack([r[1] for r in res]), names=np.array(names),
                        dates=dates.values, transform=np.array(tuple(To)[:6]),
                        scales_m=g.scales * T.a)
    print(f"{len(names)} images -> {OUT}  shape {np.stack([r[1] for r in res]).shape}")
