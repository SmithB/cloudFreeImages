"""ITS_LIVE candidate ranking for the expanded PIG ROI, 2017-10 .. 2021-03.

Scores every optical ITS_LIVE pair (dt <= 48 days) over the expanded ROI and
votes per overpass with `acquisition_clearance`.  The per-overpass clear
fraction is what picks the candidate images for the FFT spectral test.

Run from notebooks/:  python fft_stack_itslive.py
"""
import pickle
import time
from pathlib import Path

from cloudFreeImages import ROI, acquisition_clearance, pair_quality

BBOX = (-1_640_000, -310_000, -1_520_000, -210_000)
OUT = Path("results/spectral_fft")

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    roi = ROI(bbox=BBOX, crs=3031)
    pq = pair_quality(roi, start="2017-10-01", end="2021-03-31", optical_only=True,
                      max_dt_days=48, stride=2, source="granules", progress=False)
    print(f"{len(pq.pairs)} pairs scored in {time.time() - t0:.0f} s", flush=True)
    ac = acquisition_clearance(pq, min_partners=1)
    with open(OUT / "itslive_clearance.pkl", "wb") as f:
        pickle.dump(dict(acq=ac.acquisitions, masks=ac.masks, extent=ac.mask_extent,
                         pairs=pq.pairs), f)
    ac.acquisitions.drop(columns=[c for c in ac.acquisitions if c == "scene_ids"]) \
        .to_csv(OUT / "itslive_acquisitions.csv")
    print(ac.acquisitions.head(30).to_string(), flush=True)
    print(f"done in {time.time() - t0:.0f} s")
