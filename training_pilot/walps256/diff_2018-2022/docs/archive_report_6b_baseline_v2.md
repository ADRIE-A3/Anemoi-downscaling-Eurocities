# Baseline evaluation of the first diffusion downscalers 6b-1 and 6b-2 (walps256, 2018–2022)

**Interim report, Part A, 30 Nov 2026.** Part B (four continuous 14-day blocks: time coherence, daily extremes, urban heat
island, 20 vs 40 sampler steps) is running on LUMI. Its results will be added to §8 in the next version.

*Version 2 (30 Nov 2026, evening):* each figure now has its key takeaways; F02 no longer shows the bilinear bar (its
ratio is now a table in §5); §3 no longer claims that the validation loss shows convergence; the variance range in §1
now includes pr.

## 1. In short

- The diffusion downscaler beats the deterministic 6a model on the same hours for **every variable and both inputs**.
  The ensemble's CRPS is 0.61–0.78 of the 6a MAE, i.e. 22–39 % lower error in the ensemble sense.
- The 6a blur is gone. Single members keep 91–110 % of the target's 5–10 km variance with x_perfect (pr 78 %),
  and 76–97 % with x_parent (pr 73 %), against 16–69 % for 6a x_parent (pr 6 %).
- The x_parent drizzle problem of 6a is fixed. Wet-hour frequency is 9.8 % (target 9.1 %, 6a
  18.1 %), and the rain amount per wet hour is 1.00 mm/h (target 1.10, 6a 0.52).
- **Main weaknesses (the baseline to improve on):**
  1. x_parent members are too alike: spread–skill 0.61–0.87, with 1 = calibrated. Mostly this is
     a large-scale parent–EUROCITIES difference that the members cannot represent (§6.3).
  2. Heavy rain is too weak with x_parent: q99.9 6.76 vs 8.44 mm/h.
  3. Rain cells are too fragmented with x_parent: 48.7 cells per hour of 244 km², against 32.2 of
     349 km² in the target.
  4. Both runs produce trace drizzle (below 0.1 mm/h) where the target is dry.
  5. Some checkpoints in the middle of training were clearly worse, so training is unstable.

## 2. What was trained

| | 6b-1 `diff6b_x_perfect` | 6b-2 `diff6b_x_parent` |
|---|---|---|
| Input (12.5 km) | coarsened EUROCITIES (the "perfect" parent) | the real EUR-12 ERA5-driven run (the "imperfect" parent) |
| Target (2.5 km) | EUROCITIES (ALARO1-SURFEX-TEB), walps256 sub-domain, 256×256 px = 640×640 km | same |
| Model | Anemoi-D2 graph transformer, 512 channels, 16 layers, 8 heads, 62 M parameters (the 6a model) | same |
| What it predicts | fine-scale residual y − M·x (M·x = bilinear interpolation of the input) | same |
| Training | low-noise diffusion stage (EDM; noise level per sample ~ lognormal, median 0.3), 2018–2021, 20 epochs (87,600 steps × 8 samples), 8 GPUs, lr 1e-3 cosine | same |
| Cost | ≈48 GPU-h | ≈48 GPU-h |
| Sampling | 40 Heun steps, one sampler call per member, ≈7.5 s per member-hour per GPU-die | same |

The 6a deterministic model (same network, trained to predict one "average" residual) is the **twin** used as reference.
All scores compare 6b with 6a and with bilinear interpolation on **exactly the same hours and pixels**.
Two conventions apply throughout:
- The few corrupt target humidity values (D6a-8) are left out.
- Negative precipitation from the model is set to 0 before scoring.

## 3. How the training length was chosen

1. **Why sampling was needed.** In diffusion mode the validation loss is the denoising error at a *random* noise level.
   It shows that the denoising task is learned on unseen data and that the model does not overfit. It cannot show
   whether training is finished (the learning rate decays to almost zero, so every curve flattens at the end), nor
   which epoch produces the best samples.
2. **The procedure (rule D6b-10, fixed before the results).** Every 2nd epoch, 4 members were drawn on a fixed
   *selection set*: 256 hours in the odd months of 2022 (days 1, 4, 7, … at 00/06/12/18 UTC). Each variable's CRPS was
   divided by its CRPS at the last epoch, and the six ratios averaged. An earlier epoch would be chosen only if it was
   more than 1 % better than the last one.
3. **The result.** Both runs chose **epoch 20**, the last one: their scores were still improving (F01). The final scores
   below use the other half of 2022 (the even months, 252 hours), so choosing and scoring never use the same hours.

![F01: scores per saved epoch](../eval/baseline_6b/figures/F01_epoch_curves.png)

**How to read F01:** lower is better in the top row; 1 means as good as 6a. In the bottom row, 1 means a calibrated
spread. x_perfect improves smoothly, except for pr at epoch 12. x_parent jumps strongly in the first half (psl
CRPS 2.45× the 6a error at epoch 8, pr 2.93× at epoch 12) before settling. So single mid-training checkpoints can be
poor. Averaging the weights over recent steps (EMA) is a candidate for 6c.

**Key takeaways F01:**
- x_perfect beats 6a for every variable from epoch 6 on; x_parent only from epoch 14 on.
- x_perfect's spread is close to calibrated from epoch 10 on (except pr, ≈0.8). x_parent's spread–skill rises
  steadily, from 0.2–0.6 to 0.55–0.85, and is still rising at epoch 20: calibration gains most from training.
- Both runs are best at the last epoch. Part of this gain may come from the learning rate dropping to almost zero at
  the end, not from more training as such; only a run with a longer schedule can show whether more epochs help.

## 4. The scores and how to read them

| score | what it measures | how to read it |
|---|---|---|
| **MAE**, **RMSE** | mean absolute / root-mean-square difference with the target, per pixel and hour | for one deterministic field (6a, bilinear); lower = better |
| **CRPS** (fair version) | the ensemble version of MAE: mean distance of the members to the truth, minus half the mean distance between members | same units as the variable; for a single value it *equals* the MAE. So **CRPS 6b / MAE 6a < 1 means the ensemble beats 6a**. It rewards members that are close to the truth *and* a spread of the right size |
| RMSE of the ensemble mean | accuracy of the average of the members | with only 4–5 members the mean still carries noise, so slightly above 6a is expected |
| MAE of one member | one member used as if it were a deterministic forecast | always worse than 6a (a sharp field in a slightly wrong place is penalised twice); not a fair comparison, shown for completeness |
| **spread–skill** | members' spread (corrected for the small number of members) / error of their mean | **1 = the spread is a trustworthy error estimate**; < 1 members too alike (over-confident); > 1 too different |
| **rank histogram** | where the truth falls among the sorted members (rank 1 = below all, M+1 = above all) | flat = calibrated; U-shape = truth often outside the ensemble (too little spread); slope = bias |
| **spread–error diagram** | hours/pixels grouped by how much the members disagree; per group the real error | points on the diagonal = when members disagree more, the error really is larger; a constant offset = an error the members never "see" |
| **spectral ratio** | variance of a field at each wavelength / the same for the target | 1 = right amount of detail at that scale; < 0.5 = that scale is effectively missing. The **effective resolution** is the shortest wavelength down to which the ratio stays ≥ 0.5 |
| variance kept 5–10 km | the spectral ratio summed over 5–10 km wavelengths | the most direct "blur" number: 1 = sharp as the target |
| pr: wet-hour frequency / intensity / quantiles | share of hours ≥ 0.1 mm/h; mean rain in those hours; distribution tails (q99.9 = exceeded in 0.1 % of pixel-hours) | drizzle shows up as too many wet hours with too little rain; weak extremes as low quantiles |
| pr: FSS | for a threshold (0.1/1/5 mm/h), how well the *area* above it matches the target inside windows of 2.5–162 km | 1 = perfect; above ≈ 0.5 = useful at that scale; increases with window size |
| pr: rain cells | connected areas ≥ 1 mm/h: number per hour and mean size | measures whether rain is organised like in the target |

## 5. Overall skill (even months of 2022, 252 hours, 4 members)

![F02: overall skill relative to the 6a twin](../eval/baseline_6b/figures/F02_skill_summary.png)

| var | run | CRPS / MAE 6a | RMSE ens. mean / RMSE 6a | spread–skill | 5–10 km variance kept: member (6a) | mean bias member (6a) |
|---|---|---|---|---|---|---|
| huss [g/kg] | 6b-1 x_perfect | 0.69 | 1.13 | 1.04 | 1.10 (0.69) | 0.000 (0.000) |
| huss [g/kg] | 6b-2 x_parent | 0.70 | 1.04 | 0.84 | 0.97 (0.38) | -0.014 (0.056) |
| pr [mm/h] | 6b-1 x_perfect | 0.74 | 1.22 | 0.81 | 0.78 (0.64) | 0.0002 (0.0010) |
| pr [mm/h] | 6b-2 x_parent | 0.64 | 1.09 | 0.72 | 0.73 (0.06) | -0.0020 (0.0052) |
| psl [Pa] | 6b-1 x_perfect | 0.69 | 1.14 | 0.89 | 0.95 (0.87) | -0.0 (-0.0) |
| psl [Pa] | 6b-2 x_parent | 0.78 | 1.08 | 0.61 | 0.83 (0.55) | -36.0 (-21.7) |
| tas [K] | 6b-1 x_perfect | 0.61 | 1.03 | 0.97 | 0.98 (0.90) | 0.000 (-0.000) |
| tas [K] | 6b-2 x_parent | 0.71 | 1.05 | 0.73 | 0.95 (0.69) | -0.220 (-0.213) |
| uas [m/s] | 6b-1 x_perfect | 0.67 | 1.11 | 0.97 | 0.93 (0.83) | 0.000 (-0.000) |
| uas [m/s] | 6b-2 x_parent | 0.64 | 1.03 | 0.85 | 0.77 (0.16) | 0.131 (0.025) |
| vas [m/s] | 6b-1 x_perfect | 0.67 | 1.12 | 0.97 | 0.91 (0.82) | 0.000 (-0.000) |
| vas [m/s] | 6b-2 x_parent | 0.64 | 1.04 | 0.87 | 0.76 (0.16) | 0.035 (0.024) |

**How to read F02.** Each run is compared with **its own 6a twin**: the deterministic 6a model trained and evaluated
with the same input (6b-1 with 6a x_perfect, 6b-2 with 6a x_parent). Every bar is a ratio to that twin; below the
black line at 1 the 6b ensemble is better. The left and right panels can therefore not be compared in absolute terms:
the 6a error with x_parent is much larger (tas MAE 1.02 K against 0.19 K with x_perfect).

**Key takeaways F02:**
- **Green (CRPS / MAE 6a), the headline:** the ensemble beats its twin by 22–39 % for every variable and both inputs.
- **Purple (RMSE of the ensemble mean):** 3–22 % worse than 6a. 6a is trained to minimise exactly this kind of error,
  and the mean of only 4 members still contains member noise. Expected, not a weakness (§4).
- **Dark grey (MAE of one member):** 15–43 % worse than 6a. A single sharp member is punished twice for detail that is
  realistic but slightly misplaced. This is why single-field MAE/RMSE are the wrong yardstick for a generative model.

**Context: how much 6a itself gained over interpolation.** The ratio MAE bilinear / MAE 6a is 1.6–4.5 with x_perfect
but only 1.0–1.7 with x_parent. With x_perfect, the bilinear error is only the missing fine-scale detail, which 6a
largely recovers. With x_parent, most of the error is the parent-vs-EUROCITIES difference, which no downscaler can
remove; this is the same "drift floor" as in §6.3.

| MAE bilinear / MAE 6a | huss | pr | psl | tas | uas | vas |
|---|---|---|---|---|---|---|
| x_perfect | 2.11 | 1.64 | 3.51 | 4.45 | 2.89 | 2.95 |
| x_parent | 1.19 | 1.01 | 1.14 | 1.67 | 1.22 | 1.28 |

- **Bias:** x_parent members are on average 0.22 K too cold, like 6a, and psl is 36 Pa too low (6a: 22 Pa).

## 6. Where, when and how well calibrated

### 6.1 Regions and seasons

![F03: regional skill and spread–skill; regions overlap](../eval/baseline_6b/figures/F03_regions.png)

**Key takeaways F03 (regions and distance from the domain edge):**
- The gain over 6a is broad: CRPS / MAE 6a is 0.45–0.82 in every region and edge band, for both runs. There is no
  region where 6b is worse than 6a.
- Largest gains: x_parent wind over the mountains (0.45/0.47 for uas/vas against 0.64 domain-wide; 6a was very smooth
  there) and x_perfect tas over the sea (0.49).
- Smallest gains: x_parent tas in cities (0.75).
- Distance from the domain edge hardly matters, so the edges of the walps256 sub-domain do not hurt. x_parent spread is
  in fact closest to calibrated within 10 km of the edge (0.71–0.97).
- Spread–skill (bottom): x_perfect ≈1 everywhere except pr (0.62 over sea, 0.67 in cities). x_parent is below 1 in
  every region, worst for psl over the sea and coast (0.53/0.56) and tas in cities (0.69).

![F04: by season and hour of day](../eval/baseline_6b/figures/F04_seasons_hours.png)

**Key takeaways F04 (seasons and hours of day):**
- x_perfect: the gain over 6a is about the same in every season and at every hour (ratios 0.60–0.77). pr gains least
  in spring and summer (0.77/0.76), the convective seasons.
- x_parent: smallest gains for psl in winter (0.92), when the large-scale drift dominates and there is little
  fine-scale pressure detail to add, and for tas in summer (0.78). Largest: pr in autumn (0.51).
- x_parent spread–skill (dots) is lowest for psl in winter, spring and summer (≈0.55–0.63, summer worst) and at every
  hour (≈0.6). In autumn psl reaches 0.84 and pr is the lowest (0.70).
- There is no strong dependence on the hour, but only 00/06/12/18 UTC were sampled; Part B covers every hour.

![F07: CRPS 6b / MAE 6a per pixel; black line = coast](../eval/baseline_6b/figures/F07_maps_crps_ratio.png)

**Key takeaways F07 (gain per pixel):**
- x_perfect: blue (0.5–0.8) almost everywhere. tas gains most over the sea; pr is speckled with red dots, single
  heavy-rain events in which the members put the rain in the wrong place (252 hours give few events per pixel).
- x_parent: the gain follows the terrain. Wind (uas) gains most along the Alpine arc (dark blue band); tas and huss
  gain less in the Po plain and the lowlands than over the Alps. No part of the domain is systematically red.

### 6.2 Is the spread trustworthy? (calibration)

![F05: rank histograms](../eval/baseline_6b/figures/F05_rank_histograms.png)

**x_perfect** is close to calibrated for tas, wind, psl and huss: flat rank histograms, spread–skill 0.89–1.04.

**x_parent** is over-confident (spread–skill 0.61–0.87):
- psl has a clear U-shape tilted to the right: the truth is often *above* all 4 members.
- tas has too many ranks 5 in cities and mountains (≈1.3–1.4×): there the target is warmer than every member.

**pr in both runs** shows a peak at rank 1. A check on 24 hours explains it. Where the target is exactly 0 mm/h, all 4 members are still above 0 in 30 % (x_perfect) or 40 % (x_parent) of the pixel-hours, almost always below 0.1 mm/h. This is **trace drizzle** made by the diffusion noise. Counting only pixel-hours where it rains, the pr rank histogram is nearly flat (x_perfect: 1.03, 0.87, 0.91, 0.97, 1.23). A small threshold (e.g. set < 0.05 mm/h to 0), or the pr transform planned for 6c, would remove it.

**Key takeaways F05:**
- x_perfect: flat for every variable except pr, so its spread is trustworthy.
- x_parent psl: the right-hand end (rank 5) is 1.7–2.3× too frequent and rank 1 is slightly low. The truth is often
  above all members: too little spread plus the low pressure bias (−36 Pa).
- x_parent, two smaller regional signals over the sea: huss rank 5 is high (1.33; the sea air is moister than every
  member) and uas rank 1 is high (1.27; members blow too strongly from the west, matching the +0.13 m/s uas bias).

![F08: spread–skill per pixel](../eval/baseline_6b/figures/F08_maps_spread_skill.png)

**Key takeaways F08 (spread–skill per pixel):**
- x_perfect: white to light orange (≈1–1.2) almost everywhere, so calibrated or very slightly too wide. huss is a bit
  too wide over land, matching its slightly too strong small-scale variance (§6.4); pr is salt-and-pepper (few events).
- x_parent: tas, huss and uas are purple (≈0.6–0.8) over the whole domain, not in particular places. Under-dispersion
  that is uniform in space fits a large-scale cause, the drift floor of §6.3, rather than a local model error.

### 6.3 Why the x_parent members are too alike: the "drift floor"

![F06: spread–error diagram (10 groups by spread)](../eval/baseline_6b/figures/F06_reliability.png)

**How to read F06:** all pixel-hours are sorted into 10 groups by how much the members disagree (x axis). For each
group, the y axis gives the real error of the ensemble mean. On the diagonal, the members' disagreement is a
trustworthy error bar. Above it, the error is larger than the members admit.

**Key takeaways F06:** x_perfect lies on the diagonal for every variable. The x_parent curves run parallel to the
diagonal but shifted upwards: an error that is there even when the members agree. This offset is large for psl
(≈115 Pa) and tas (≈1.2 K), smaller for huss (≈0.6 g/kg) and small for the winds (≈0.3 m/s).

**Plain explanation.**
1. EUROCITIES is a separate model run. Inside its domain it develops its own weather and drifts slightly away from
   the parent run that drives it: a low may be ~1 hPa deeper or a little shifted, a valley ~1 K colder or warmer.
   (This is the phase-locking result of the dataset work.)
2. With **x_parent**, the difference between input and truth therefore has two parts:
   - (a) the fine-scale detail that a 12.5 km field cannot carry. This is what downscaling should add, and what the
     members vary.
   - (b) the large-scale drift between the two runs. The input carries no information about it, so all members
     share the same large scale (they are all built on the same M·x). The drift is part of the error, but not of
     the spread.
3. The spread–error diagram shows exactly this:
   - x_parent psl: in the group where the members agree most (they differ by only 23 Pa), the real error of
     their mean is still 115 Pa. In the group where they disagree most (147 Pa), it is 155 Pa.
     So about 115 Pa of error is always there and never shows up as spread.
   - x_parent tas: the same picture, with members differing by 0.30 K while the error is 1.17 K.
   - x_perfect has almost no such floor (psl: spread 0.6 Pa → error 2 Pa), because there the input *is* EUROCITIES' own large scale.

**What it means.**
- For scoring against EUROCITIES, x_parent ensembles will look over-confident as long as the members only vary fine scales.
- Whether the spread *should* include the drift is a design question (discussed on 19 Nov). For downscaling a GCM-driven
  12.5 km run, the drift is a property of the training pair, not real downscaling uncertainty. Learning it as spread would
  redraw weather the input already fixes, and independently every hour.
- **Ways forward:**
  1. Report the floor separately: score x_parent members against EUROCITIES *and* against how well the input matches EUROCITIES at large scales.
  2. The hybrid run (6b-3, already training) and the high-noise fine-tune (6b-4) can change how much large-scale residual the members produce.
  3. A large-scale correction of the parent before downscaling (e.g. quantile mapping) is an alternative.

### 6.4 Realism of single members: how much detail

![F09: spectral ratio member/target, 6a and bilinear](../eval/baseline_6b/figures/F09_spectra.png)

**Key takeaways F09:**
- **Effective resolution.** It is 5 km (the grid limit) for all members, for every variable except x_parent pr.
  - x_parent pr is "not defined" only because its large scales, which come from the parent, already fall below 0.5 of the target.
  - The detail that 6b adds there is large: 73% of the target's 5–10 km variance, against 6% for 6a.
- **pr in both runs:**
  - 30–40 % *too much* power below ~5 km;
  - 20–40 % *too little* at 10–100 km.
  - Rain is speckled at grid scale and not organised enough at the scale of showers (see §7).
- **huss with x_perfect:** slightly too much small-scale variance (1.10 at 5–10 km).
- **6a for comparison (dark grey):** with x_parent, 6a loses half or more of the variance below 50–100 km for wind, huss and pr;
  this is the 6a blur that 6b removes.
- **Large scales with x_parent:** at 100–600 km the pr ratio is only ≈0.3–0.5 for members, 6a and bilinear alike:
  EUR-12 rain has about half the large-scale variance of EUROCITIES, and no downscaler adds that back. For the winds,
  bilinear x_parent has *too much* variance at 50–200 km (1.2–1.5); 6a and 6b bring it back to ≈0.9.

## 7. Precipitation

![F10: pr quantiles, wet-hour frequency and intensity per region](../eval/baseline_6b/figures/F10_pr_distribution.png)

**Key takeaways F10:**
- **Quantile–quantile (left):** x_perfect members follow the target from the median up to q99.99. x_parent members
  follow it up to ≈q99.9 and are then slightly low (15.1 vs 17.4 mm/h at q99.99). 6a x_parent is far too high in the
  drizzle range and far too low in the extremes (7.0 mm/h at q99.99).
- **Wet-hour frequency (middle):** 6a x_parent has about twice the target's wet hours in every region. The 6b members
  match the target to within about 1 percentage point everywhere, mountains included.
- **Intensity (right):** x_perfect members match in every region; x_parent members are ≈10 % too weak everywhere;
  6a x_parent gives about half the target intensity.

![F11: FSS and rain-cell sizes](../eval/baseline_6b/figures/F11_pr_structure.png)

**How to read F11:** the three FSS panels are for the thresholds 0.1, 1 and 5 mm/h. Each curve gives how well the
rain area above the threshold matches the target, as a function of window size (x axis, 2.5–162 km). The dotted line
is the "useful" level. The right panel counts rain cells (connected areas ≥ 1 mm/h) per hour by size class.

**Key takeaways F11:**
- x_perfect (solid) is close to 1 everywhere: with the right large-scale rain as input, the position is right too.
- x_parent at 1 mm/h: members are below 6a at small windows (0.32 vs 0.42 at 2.5 km) and catch up at ≈100 km. This is
  the double penalty of a sharp, slightly misplaced cell, not worse placement.
- x_parent at 5 mm/h: members are better than 6a and bilinear at every window (0.43 vs 0.29 at 162 km), but no curve
  reaches the useful level. Heavy-rain *placement* is not reliable at any scale with x_parent input.
- Cell sizes: the members' large cells (> 65 px) are about right; x_parent members have about twice the target's
  number of the smallest cells (1 px = 6.25 km²). This is the grid-scale speckle also seen in the spectra (F09).

| pr (even months) | target | 6b-1 member | 6a x_perfect | 6b-2 member | 6a x_parent | bilinear x_parent |
|---|---|---|---|---|---|---|
| wet hours ≥ 0.1 mm/h [%] | 9.1 | 9.2 | 9.3 | 9.8 | 18.1 | – |
| mean wet-hour intensity [mm/h] | 1.10 | 1.10 | 1.08 | 1.00 | 0.52 | – |
| q99.9 [mm/h] | 8.44 | 8.36 | 8.36 | 6.76 | 4.12 | 7.12 |
| q99.99 [mm/h] | 17.42 | 16.34 | 16.55 | 15.06 | 6.95 | 11.69 |
| rain cells ≥ 1 mm/h per hour | 32.2 | 34.7 | 25.2 | 48.7 | 14.9 | 3.0 |
| mean cell size [km²] | 349 | 325 | 445 | 244 | 611 | 3910 |
| FSS ≥ 5 mm/h, 162 km window | – | 1.00 | 1.00 | 0.43 | 0.29 | 0.32 |

**Summary of the table:**
- **x_perfect** reproduces the rain climatology almost perfectly: frequency, intensity, tails and cell counts.
- **x_parent:**
  - the members fix the 6a drizzle;
  - heavy rain gains a lot over 6a but stays ~20 % too weak in the q99.9;
  - rain falls in too many, too small cells.
- **FSS (where the rain is):**
  - for light and moderate rain, x_parent members score lower than 6a at small windows. This is the double penalty of a sharp cell placed slightly wrong.
  - for heavy rain (≥ 5 mm/h) they are clearly better than 6a and bilinear at every scale.

## 8. Part B (running): what it will add

Part A uses scattered hours (4 per day, every 3rd day), so it cannot judge **sequences**. Part B samples **every hour**
of four 14-day blocks of 2022 with 5 members, for both runs, plus 6a and bilinear on the same hours. The blocks were
chosen objectively from the target (rule D6b-12, fixed before any score):

| block | dates (2022) | why |
|---|---|---|
| DJF | 6–19 Jan | coldest 14 days of the winter (valley cold pools, inversions) |
| MAM | 20 Mar–2 Apr | wettest 14 days of the spring |
| JJA | 23 Jul–5 Aug | hottest 14 days of the summer (heatwave) |
| SON | 9–22 Nov | wettest 14 days of the autumn |

What it will show (figures F12–F17):

1. **Time coherence (D18).** The members are drawn independently for every hour.
   - How much of the fine-scale pattern survives from one hour to the next (lag-1 h autocorrelation, member vs target vs 6a)?
   - How jumpy are the members (hour-to-hour change)?
2. **Daily extremes.** Daily Tmax/Tmin errors. A maximum over 24 independent draws may come out too warm, which matters for heat indices.
3. **Threshold counts.** Tropical nights (Tmin > 20 °C) in the JJA block and frost nights in the DJF block, for city, rural and mountain pixels.
4. **Daily precipitation.** Daily pr totals and wet-spell lengths: do the hourly draws add up to realistic daily rain and spells?
5. **Urban heat island.** The daily cycle of city − rural tas for Milan, Lyon, Turin and Marseille in the hot and the cold block, plus hourly time series at a city and a mountain pixel.
6. **Per-block scores** with 5 members.
7. **20 vs 40 sampler steps** on the JJA block (half the sampling cost).

## 9. Caveats

- **Sample size.** Part A covers 252 hours at 4 synoptic hours, 4 members, one year (2022). Small differences (a few %) are within sampling noise.
- **Target defects.** EUROCITIES itself has defects: the urban tas jumps are *not* removed; only the corrupt huss values are masked.
- **Domain.** walps256 is one 640 km sub-domain (W Alps, Po plain, Gulf of Lion); the full domain may behave differently.
- **Regions overlap**, and the city/rural masks are simple (D6b-13), not those of the UHI paper.
- **The 6a x_parent twin** is the last-epoch model, which slightly overfits huss.

## 10. Files

- **Report and figures:** this report = `docs/report_6b_baseline.md` on LUMI (`training_pilot/walps256/diff_2018-2022/`); full-size figures in `eval/baseline_6b/figures/`.
- **All numbers:** `eval/baseline_6b/baseline_6b_metrics_partA.csv` (app: [baseline_6b_metrics_partA.csv](../eval/baseline_6b/baseline_6b_metrics_partA.csv)).
- **Code:** `scripts/14_evaluate_6b.py` (computation), `16_baseline_figures_6b.py` (figures), `15_choose_blocks_6b.py` (blocks), `13_select_epoch_6b.py` (epoch rule); decisions D6b-10…D6b-14 in `docs/DECISIONS.md`.
