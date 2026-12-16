# Where the thumbnail test works and where it fails

Made by `notebooks/gl_water_workflow/triage_examples.py`.

### Coastal glacier: Umiamako_demo, 2023-24 melt seasons

179 usable overpasses; 179 have both a thumbnail score and a verdict.  Truth: the 30 m texture classifier's share of the judged part of the box that is clear: clear >= 75%, cloudy <= 25%, mixed between; passes with under 30% of the box judged get no verdict.

Rank (Spearman) correlation of the thumbnail score with the truth measure: **+0.84** (+1 = the test orders the overpasses exactly as the truth does; 0 = no relation; negative = the wrong way round).

| truth | overpasses | median thumbnail score | rejected by the thumbnail test | rejected by the catalogue cut |
|---|---:|---:|---:|---:|
| clear | 64 | 0.73 | 0 (0%) | 0 (0%) |
| mixed | 28 | 0.63 | 0 (0%) | 1 (4%) |
| cloudy | 87 | 0.22 | 57 (66%) | 36 (41%) |

Thumbnail score = browse texture / the most textured browse within 30 days (a number from 0 to 1); the test rejects below 0.3.  Catalogue cut = USGS scene cloud cover above 80 %.

As shipped (catalogue cut, then the thumbnail test): skips 68 of 179, of which 0 would have been usable movie frames (≥ 75 % of the box judged clear; 57 in all).

### Interior snow: Summit, 2023 melt season

114 usable overpasses; 110 have both a thumbnail score and a verdict.  Truth: station contrast (see the script's ``inland_truth``): ground visible >= 5, hidden <= 2, ambiguous between.  It judges a 6 km window at the station, not the whole 24 km box.  4 overpasses had too little data at the station.

Rank (Spearman) correlation of the thumbnail score with the truth measure: **-0.15** (+1 = the test orders the overpasses exactly as the truth does; 0 = no relation; negative = the wrong way round).

| truth | overpasses | median thumbnail score | rejected by the thumbnail test | rejected by the catalogue cut |
|---|---:|---:|---:|---:|
| clear | 35 | 0.30 | 18 (51%) | 17 (49%) |
| mixed | 25 | 0.26 | 15 (60%) | 12 (48%) |
| cloudy | 50 | 0.34 | 23 (46%) | 17 (34%) |

Thumbnail score = browse texture / the most textured browse within 30 days (a number from 0 to 1); the test rejects below 0.3.  Catalogue cut = USGS scene cloud cover above 80 %.

As shipped (catalogue cut, then the thumbnail test): skips 73 of 114, of which 22 show the ground plainly at the station (35 in all).

### Does the seam between scenes matter?

Where an overpass's scenes meet, the JPEG fill is not exactly 0, so a dark seam crosses the box and adds texture of its own.  Scored again with each scene's fill edge trimmed before stitching (`gl_stack.browse_grey(..., trim=k)`, k browse pixels of ~256 m):

| site | trim (browse px) | rank correlation | rejected: clear | mixed | cloudy |
|---|---:|---:|---:|---:|---:|
| Umiamako_demo | 0 | +0.84 | 0% | 0% | 66% |
| Umiamako_demo | 3 | +0.85 | 0% | 0% | 70% |
| Umiamako_demo | 6 | +0.86 | 0% | 0% | 71% |
| Summit | 0 | -0.15 | 51% | 60% | 46% |
| Summit | 3 | -0.21 | 63% | 72% | 62% |
| Summit | 6 | -0.41 | 83% | 84% | 58% |

Trim 0 is the test as shipped.  At the coast the seams barely matter.  At Summit, removing them makes the test worse: the seams were adding texture at random, and without them clear snow is rejected more often than cloud.
