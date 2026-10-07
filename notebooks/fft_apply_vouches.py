"""Rebuild the FFT clear-sky references with the hand vouches and vetoes, and compare.

Run from notebooks/ after the stack's classify.npz exists:
    python fft_apply_vouches.py [s2|landsat ...]        (default: both)

For each stack, Vouches.rebuild() reruns the per-season reference with
candidates = ITS_LIVE-vouched (il >= 0.5) or hand-vouched, less vetoed cells
(manual_vouch.npz, from vouch_gui.py).  classify.npz is left untouched; the
"hand" reference goes to classify_vouched.npz with the same key layout as the
"il" one (ref/nmem/spread/dep, per season).

Writes, in the stack's results directory:
- classify_vouched.npz     ref_hand, nmem_hand, spread_hand, dep_hand
- vouched_summary.csv      per image: cells judged, clean share and flips, il vs hand
- vouched_scenes.png       (s2) four labelled images, departure before / after / change
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from vouch_gui import STACKS, THR, Vouches


def verdict(dep):
    """0 = no reference here, 1 = clean (< THR), 2 = departs."""
    v = np.zeros(dep.shape, "int8")
    ok = np.isfinite(dep)
    v[ok] = np.where(dep[ok] < THR, 1, 2)
    return v


def apply(stack):
    v = Vouches(stack)
    R = STACKS[stack]["results"]
    c = np.load(R / "classify.npz", allow_pickle=True)
    dep_il = c["dep_il"]
    out = v.rebuild()
    ref = out["ref"] if c["ref_il"].ndim == 4 else out["ref"][0]      # Landsat: one season, no axis
    nmem = out["nmem"] if c["ref_il"].ndim == 4 else out["nmem"][0]
    spread = out["spread"] if c["ref_il"].ndim == 4 else out["spread"][0]
    np.savez_compressed(R / "classify_vouched.npz", ref_hand=ref, nmem_hand=nmem, spread_hand=spread,
                        dep_hand=out["dep"], names=np.array(v.names),
                        n_hand=v.hand.sum((1, 2)), n_veto=v.veto.sum((1, 2)))

    a, b = verdict(dep_il), verdict(out["dep"])
    rows = []
    for i, nm in enumerate(v.names):
        ai, bi = a[i], b[i]
        rows.append(dict(
            name=nm, date=v.dates[i].date(), season=v.season[i],
            hand=int(v.hand[i].sum()), veto=int(v.veto[i].sum()),
            judged_il=int((ai > 0).sum()), judged_hand=int((bi > 0).sum()),
            clean_il=np.mean(ai[ai > 0] == 1) if (ai > 0).sum() > 50 else np.nan,
            clean_hand=np.mean(bi[bi > 0] == 1) if (bi > 0).sum() > 50 else np.nan,
            gained=int(((ai == 0) & (bi > 0)).sum()), lost=int(((ai > 0) & (bi == 0)).sum()),
            to_clean=int(((ai == 2) & (bi == 1)).sum()), to_departs=int(((ai == 1) & (bi == 2)).sum()),
            # the user's own labels, scored by each reference
            veto_departs_il=int((v.veto[i] & (ai == 2)).sum()), veto_departs_hand=int((v.veto[i] & (bi == 2)).sum()),
            hand_clean_il=int((v.hand[i] & (ai == 1)).sum()), hand_clean_hand=int((v.hand[i] & (bi == 1)).sum()),
        ))
    sm = pd.DataFrame(rows).sort_values("date")
    sm.to_csv(R / "vouched_summary.csv", index=False, float_format="%.3f")

    print(f"\n=== {v.label} ===")
    for s, yr in enumerate(v.seasons):
        il_ref = np.isfinite(v.ref_il[s][0])
        h_ref = np.isfinite(out["ref"][s][0])
        g = sm[sm.season == yr]
        print(f"{yr}-{(yr + 1) % 100:02d}: reference cells {il_ref.sum():,} -> {h_ref.sum():,} "
              f"(+{(h_ref & ~il_ref).sum():,} / -{(il_ref & ~h_ref).sum():,});  "
              f"verdicts gained {g.gained.sum():,}, lost {g.lost.sum():,}, "
              f"departs->clean {g.to_clean.sum():,}, clean->departs {g.to_departs.sum():,}")
    lab = sm[(sm.hand > 0) | (sm.veto > 0)]
    print(f"labelled images: {len(lab)};  vetoed cells departing: il {lab.veto_departs_il.sum():,} -> "
          f"hand {lab.veto_departs_hand.sum():,} of {lab.veto.sum():,};  "
          f"hand-vouched cells clean: il {lab.hand_clean_il.sum():,} -> hand {lab.hand_clean_hand.sum():,} "
          f"of {lab.hand.sum():,}")
    return sm


def figure(sel, out="vouched_scenes.png"):
    """S2: image | departure, ITS_LIVE reference | departure, + hand labels | change.

    Departures are on the epoch grid; magenta outlines = vetoed cells, green = hand-vouched.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fft_stack_figures import EXT, km_axes, tif
    from vouch_gui import read_gray

    R = STACKS["s2"]["results"]
    c = np.load(R / "classify.npz", allow_pickle=True)
    h = np.load(R / "classify_vouched.npz", allow_pickle=True)
    v = Vouches("s2")
    fig, axs = plt.subplots(len(sel), 4, figsize=(28, 6.4 * len(sel)), layout="constrained", squeeze=False)
    for r, nm in enumerate(sel):
        i = v.names.index(nm)
        a, e, lo, hi = read_gray(tif(nm))
        e = tuple(x / 1e3 for x in e)
        axs[r, 0].imshow(a, cmap="gray", vmin=lo, vmax=hi, extent=e)
        axs[r, 0].set_title(f"{nm}  (red band, 2-98% stretch)")
        for col, d, lab in [(1, c["dep_il"][i], "ITS_LIVE reference"), (2, h["dep_hand"][i], "ITS_LIVE + hand labels")]:
            ok = np.isfinite(d)
            m = axs[r, col].imshow(d, extent=EXT, cmap="inferno", vmin=0, vmax=1)
            axs[r, col].set_title(f"departure, {lab}\nclean (<{THR}) = {np.mean(d[ok] < THR):.2f} of {ok.sum():,} cells")
            fig.colorbar(m, ax=axs[r, col], shrink=0.85)
        dd = h["dep_hand"][i] - c["dep_il"][i]
        new = np.isfinite(h["dep_hand"][i]) & ~np.isfinite(c["dep_il"][i])
        gone = ~np.isfinite(h["dep_hand"][i]) & np.isfinite(c["dep_il"][i])
        axs[r, 3].set_facecolor("#e1e0d9")
        m = axs[r, 3].imshow(dd, extent=EXT, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        axs[r, 3].contourf(new, levels=[0.5, 1], colors="none", hatches=["////"], extent=EXT, origin="upper")
        axs[r, 3].contourf(gone, levels=[0.5, 1], colors="none", hatches=["\\\\\\\\"], extent=EXT, origin="upper")
        axs[r, 3].set_title(f"change (hand - ITS_LIVE); hatched / = newly judged ({new.sum():,}),\n"
                            f"hatched \\ = no longer judged ({gone.sum():,})")
        fig.colorbar(m, ax=axs[r, 3], shrink=0.85)
        for ax in axs[r, 1:]:
            for mask, col in [(v.veto[i], "#d10d8c"), (v.hand[i], "#1baf7a")]:
                if mask.any():
                    ax.contour(mask, levels=[0.5], colors=col, linewidths=1.2, extent=EXT, origin="upper")
            ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3])
        for ax in axs[r]:
            km_axes(ax)
    fig.suptitle("Sentinel-2: spectral departure before and after the hand labels "
                 "(magenta = vetoed cells, green = hand-vouched, epoch grid)", fontsize=17)
    fig.savefig(R / out, dpi=90)
    plt.close(fig)
    print("wrote", R / out)


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for st in sys.argv[1:] or ["s2", "landsat"]:
        sm = apply(st)
        print(sm[(sm.hand > 0) | (sm.veto > 0) | (sm.gained + sm.lost + sm.to_clean + sm.to_departs > 0)]
              .drop(columns=["date"]).to_string(index=False))
        if st == "s2":
            figure(["S2B 20190121T14", "S2B 20191118T14", "S2B 20191207T14", "S2B 20201111T14"])
