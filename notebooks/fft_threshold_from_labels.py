"""Choose the FFT departure threshold from the hand labels (Sentinel-2 stack).

Run from notebooks/ after vouch_gui.py labels exist:  python fft_threshold_from_labels.py

Labels (manual_vouch.npz, per image and epoch cell):
- cloudy = vetoed cells.  A vetoed image is never a candidate at that cell, so its
  departure from the hand reference is already held out.
- clear  = hand-vouched cells.  These are reference candidates, so each is scored
  against a reference rebuilt without its own image (leave-one-image-out).
- "implicit clear" = ITS_LIVE-vouched cells you left un-vetoed in images where you
  vetoed something.  Weaker: it assumes you reviewed the whole image.  Also held out.

Smooth / rough ice split as in fft_stack_figures.py (reference 120-240 m power < -6.3).
Images are weighted equally, so one heavily labelled image doesn't set the threshold.

Writes results/spectral_fft/threshold_labels.{csv,png}.
"""
import warnings

import matplotlib
import numpy as np
import pandas as pd

from fft_stack_classify import departure, reference
from vouch_gui import STACKS, THR, Vouches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = STACKS["s2"]["results"]
SMOOTH = -6.3
TS = np.round(np.arange(0.05, 1.501, 0.01), 2)


def held_out(v, i, cells):
    """Departure of image i at *cells* (bool ny x nx) from its season's hand reference without image i."""
    ii = np.flatnonzero(v.sidx == v.sidx[i])
    r, c = np.nonzero(cells)
    P = v.P[ii][:, :, r, c][:, :, None, :]                        # (n, nb, 1, m)
    cand = (v.valid & ((v.il >= 0.5) | v.hand) & ~v.veto)[ii][:, r, c][:, None, :]
    cand[ii == i] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref, _, _ = reference(P, cand)
    d = np.full(cells.shape, np.nan, "float32")
    d[r, c] = departure(P[ii == i], ref)[0, 0]
    ref0 = np.full(cells.shape, np.nan, "float32")
    ref0[r, c] = ref[0, 0]
    return d, ref0


def labelled_cells(v, h):
    rows = []
    for i in np.flatnonzero(v.hand.any((1, 2)) | v.veto.any((1, 2))):
        sets = []
        if v.veto[i].any():
            ref0 = h["ref_hand"][v.sidx[i], 0]
            sets.append(("cloudy", v.veto[i], h["dep_hand"][i], ref0))
        if v.hand[i].any():
            sets.append(("clear", v.hand[i], *held_out(v, i, v.hand[i])))
        if v.veto[i].any():
            imp = v.il_vouched[i] & ~v.veto[i] & ~v.hand[i]
            sets.append(("implicit clear", imp, *held_out(v, i, imp)))
        for lab, m, d, ref0 in sets:
            ok = m & np.isfinite(d)
            rows.append(pd.DataFrame(dict(name=v.names[i], season=v.season[i], label=lab, dep=d[ok],
                                          ice=np.where(ref0[ok] < SMOOTH, "smooth", "rough"),
                                          unscored=int((m & ~np.isfinite(d)).sum()))))
    return pd.concat(rows, ignore_index=True)


def rates(df, lab, ts=TS):
    """Per threshold, image-weighted share of *lab* cells with dep >= t (cloudy) or < t (clear)."""
    g = [x.dep.values for _, x in df[df.label == lab].groupby("name")]
    if not g:
        return np.full(len(ts), np.nan)
    f = np.array([[np.mean(d >= t) for t in ts] for d in g])
    return f.mean(0) if lab == "cloudy" else 1 - f.mean(0)


if __name__ == "__main__":
    v = Vouches("s2")
    h = np.load(R / "classify_vouched.npz", allow_pickle=True)
    df = labelled_cells(v, h)

    print("labelled cells scored (unscored = no reference there):")
    print(df.groupby(["label", "ice"]).dep.agg(["size", "median"]).round(3).to_string())
    print(df.groupby(["label", "name"]).agg(n=("dep", "size"), median=("dep", "median"),
                                            unscored=("unscored", "first")).round(3).to_string())

    out = []
    fig, axs = plt.subplots(1, 3, figsize=(24, 7.5), layout="constrained")
    for k, (ice, sub) in enumerate([("all", df), ("smooth", df[df.ice == "smooth"]), ("rough", df[df.ice == "rough"])]):
        caught = rates(sub, "cloudy")
        for clear_lab in ["clear", "implicit clear"]:
            kept = rates(sub, clear_lab)
            if np.isnan(kept).all():
                continue
            ba = (caught + kept) / 2
            j = int(np.nanargmax(ba))
            jt = int(np.argmin(np.abs(TS - THR)))
            out.append(dict(ice=ice, clear_set=clear_lab, best_t=TS[j], balanced_acc=ba[j],
                            cloud_caught=caught[j], clear_kept=kept[j],
                            ba_at_0_3=ba[jt], caught_at_0_3=caught[jt], kept_at_0_3=kept[jt]))
            ls = "-" if clear_lab == "clear" else "--"
            axs[k].plot(TS, kept, ls, color="#1baf7a", lw=2, label=f"{clear_lab} kept (dep < t)")
            axs[k].axvline(TS[j], ls=ls, color="#555", lw=1)
        axs[k].plot(TS, caught, color="#d10d8c", lw=2, label="vetoed (cloudy) caught (dep >= t)")
        axs[k].axvline(THR, color="#bbb", lw=3, zorder=0, label=f"current {THR}")
        n = sub.groupby("label").size().to_dict()
        axs[k].set_title(f"{ice} ice: " + ", ".join(f"{l} {c:,}" for l, c in n.items()), fontsize=13)
        axs[k].set_xlabel("departure threshold t (RMS log10)")
        axs[k].set_ylim(0, 1.02)
        axs[k].grid(color="#e1e0d9", lw=0.8)
        axs[k].legend(frameon=False, loc="lower right")
    axs[0].set_ylabel("share of labelled cells, images weighted equally")
    fig.suptitle("Sentinel-2: departure threshold from the hand labels (clear cells held out of their own "
                 "reference; grey dashed/solid = best balanced accuracy)", fontsize=16)
    fig.savefig(R / "threshold_labels.png", dpi=90)
    res = pd.DataFrame(out)
    res.to_csv(R / "threshold_labels.csv", index=False, float_format="%.3f")
    print(res.round(3).to_string(index=False))
