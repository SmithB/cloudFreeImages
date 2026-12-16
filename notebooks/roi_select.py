"""Pick, for each season and each solar geometry, the clearest overpass covering the ROI.

A sun-synchronous orbit sees one place at one local solar time, so over a
season the sun traces a loop in (azimuth, elevation) and the date fixes where
on it an overpass sits.  Over Crosson the three descending paths (6, 7, 8) are
within ~1.5 deg of each other in azimuth, so the loop is nearly one curve:
from (59 deg, 6 deg) in September up to (65 deg, 31 deg) at the solstice,
round to (68 deg, 25 deg) in late January and back down to (62 deg, 6 deg) in
late March.  A set of images with one solar geometry is a *box* on that loop,
and three boxes are far enough apart to be different images of the same ice:

    spring    azimuth 57-62, elevation 12-26   October to mid November
    solstice  azimuth 63-70, elevation 26-32   December to January
    autumn    azimuth 63-70, elevation 12-25   February to early March

Each season's pick is the overpass in the box with the largest cloud-free
share of the *zone* (the rifts, by default), with the whole-polygon share as
the tie-break.  The box is deliberately not relaxed when a season has nothing
clear in it: widening it in time walks the sun round the loop and the set
stops being one geometry.  The season is reported with its best cloudy
overpass instead, marked ``qualifies=False``, so the gap is visible and so is
what is in it.

Run from notebooks/, after roi_classify.py:

    python roi_select.py Crosson

Writes results/<roi>/selection.csv (the pick and two runners-up per season and
box), selection.png (the solar geometry of the picks and their clear shares)
and a contact sheet per box.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import roi_sheet as rs

# A set is a box in sun elevation and azimuth, not a range of dates: dates are only a proxy for
# the geometry, and relaxing a date range to reach a cloudy season walks the sun round the loop
# it traces over a season, which is the one thing the set is not allowed to do.  The boxes below
# come from the record itself (see choose()).
WINDOWS = {
    "spring": dict(az=(57, 62), el=(12, 26)),    # Oct-mid Nov: low sun, light from the north-east
    "solstice": dict(az=(63, 70), el=(26, 32)),  # Dec-Jan: the highest sun, light from further east
    "autumn": dict(az=(63, 70), el=(12, 25)),    # Feb-early Mar: spring's sun height, autumn's bearing
}
FAMILY = "descending"
ZONE = "rift_zone"       # the area that has to be clear; "" to use the whole polygon
BAR = 0.85               # clear share of the zone a pick must reach
MIN_DATA = 0.97          # share of the polygon the overpass must cover


def choose(tab, windows=WINDOWS, family=FAMILY, zone=ZONE, bar=BAR, n_alt=2):
    """Best overpass per season in each sun-angle box, and its two runners-up.

    The boxes were placed from a scan of every date window 30-60 days wide over
    the record: those spanning the solstice reach 9-11 of the 14 seasons with
    the sun within 2 deg of 30, the October ones reach 8 with the sun at
    15-25 deg but the azimuth within 2 deg, and nothing reaches more than 11.
    The coast is cloudy -- one descending overpass in eight is clear -- and
    before Landsat 9 there were only four of them a month.

    A season whose box holds nothing clear enough still returns its best
    overpass, marked ``qualifies=False``, so the gap and what sits in it are
    both visible.  Only an empty box gives a row with no key.
    """
    col = f"clear_{zone}" if zone else "clear_frac"
    d = tab[(tab.family == family) & (tab.data_frac >= MIN_DATA)].copy()
    d["date"] = pd.to_datetime(d.date)
    rows = []
    for name, box in windows.items():
        inbox = d[(d.sun_az >= box["az"][0]) & (d.sun_az <= box["az"][1])
                  & (d.sun_el >= box["el"][0]) & (d.sun_el <= box["el"][1])]
        for season in sorted(tab.season.unique()):
            g = inbox[inbox.season == season].sort_values([col, "clear_frac"], ascending=False)
            if not len(g):
                rows.append(dict(window=name, season=season, key=None))
                continue
            for rank, (_, r) in enumerate(g.head(1 + n_alt).iterrows()):
                rows.append(dict(window=name, season=season, rank=rank, key=r.key, date=r.date.date(),
                                 path=r.path, sun_el=r.sun_el, sun_az=r.sun_az,
                                 clear_zone=r[col], clear_frac=r.clear_frac, patch_km2=r.patch_km2,
                                 partner_d=r.partner_d, catalog_cc=r.catalog_cc,
                                 n_in_box=len(g), qualifies=bool(r[col] >= bar)))
    return pd.DataFrame(rows)


def report(sel, zone=ZONE):
    """One line per window summarising coverage and how consistent the sun angles came out."""
    out = []
    for name, g in sel[sel["rank"] == 0].groupby("window"):
        q = g[g.qualifies == True]                           # noqa: E712 -- column holds NaN too
        out.append(dict(window=name, seasons=len(g), picked=len(q),
                        el=f"{q.sun_el.min():.0f}-{q.sun_el.max():.0f}", el_sd=round(q.sun_el.std(), 1),
                        az=f"{q.sun_az.min():.0f}-{q.sun_az.max():.0f}", az_sd=round(q.sun_az.std(), 1),
                        clear_zone_min=round(q.clear_zone.min(), 2),
                        clear_frac_min=round(q.clear_frac.min(), 2)))
    return pd.DataFrame(out)


def sun_figure(sel, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    best = sel[(sel["rank"] == 0) & (sel.qualifies == True)]       # noqa: E712
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for name, g in best.groupby("window"):
        axs[0].scatter(g.sun_az, g.sun_el, s=45, label=f"{name} ({len(g)} seasons)")
        for _, r in g.iterrows():
            axs[0].annotate(str(r.season), (r.sun_az, r.sun_el), fontsize=7,
                            xytext=(3, 3), textcoords="offset points")
        axs[1].plot(g.season, g.clear_zone, "o-", label=f"{name}: rift zone")
        axs[1].plot(g.season, g.clear_frac, "^--", alpha=0.5, label=f"{name}: whole polygon")
    axs[0].set_xlabel("sun azimuth (deg)")
    axs[0].set_ylabel("sun elevation (deg)")
    axs[0].set_title("solar geometry of the picked overpasses")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)
    axs[1].set_xlabel("season (year of its January)")
    axs[1].set_ylabel("cloud-free share")
    axs[1].set_ylim(0, 1.02)
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "Crosson"
    d = Path(f"results/{name.lower()}")
    tab = pd.read_csv(d / "summary.csv")
    sel = choose(tab)
    sel.to_csv(d / "selection.csv", index=False)
    pd.set_option("display.width", 200)
    print(report(sel).to_string(index=False), flush=True)
    print(flush=True)
    print(sel[sel["rank"] == 0].drop(columns=["rank"]).to_string(index=False), flush=True)
    sun_figure(sel, d / "selection.png")
    for w, g in sel[(sel["rank"] == 0) & sel.key.notna()].groupby("window"):
        g = g.sort_values("season")
        rows, clear = rs.load(name, list(g.key))
        labels = [f"{r.name}\n{int(s)}  sun {r.sun_el:.0f}/{r.sun_az:.0f}  rift {z:.2f}  all {r.clear_frac:.2f}"
                  + ("" if q else "  (below bar)")
                  for (_, r), s, z, q in zip(rows.iterrows(), g.season, g.clear_zone, g.qualifies)]
        rs.sheet(name, list(g.key), labels, clear, ncol=4, out=d / f"set_{w}.png",
                 title=f"{name}: {w} set -- sun elevation {WINDOWS[w]['el'][0]}-{WINDOWS[w]['el'][1]} deg, "
                       f"azimuth {WINDOWS[w]['az'][0]}-{WINDOWS[w]['az'][1]} deg; clearest overpass of each season")
