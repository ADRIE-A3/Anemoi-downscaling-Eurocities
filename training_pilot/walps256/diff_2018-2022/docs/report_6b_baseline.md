# Baseline evaluation of the first diffusion downscalers dif_pmf and dif_imf (walps256, 2018–2022)

**Baseline report, Parts A and B, 30 Nov 2026.** Part B (four continuous 14-day blocks: time coherence, daily extremes, urban heat
island, 20 vs 40 sampler steps) is in §8.

*Version 10 (1 Dec 2026):* new §10 'Way forward' (trade-off, fixes with expected effect, evaluation incl. the drift-free target, proposed order); conceptual insight 2 and the §9 conclusion reworded (EUROCITIES is not the truth; the cell-scale urban gap is a training-set artefact); TEB-fixed data noted. *Version 9:* city/rural definition at F15 spelled out (urban pixels within 12 km of the city centre). *Version 8:* new naming everywhere (pmf/imf, det/dif, memb, dif_pmf_on_parent; table above §1), all figures redrawn with it. *Version 7:* §9 added (test: pmf model on EUR-12 input, F19) with its summary as conceptual insight 2; F09 gets a feature-size axis, F10 a clearer legend. *Version 6:* heading renamed to "Conceptual insights". *Version 5:* §1 gets an "Insights" item; its first point explains the three parts of the parent–EUROCITIES drift and the ensemble design choice. *Version 4:* F18 (pr trace drizzle) added in §6.2 with numbers from all 252 hours (the earlier 24-hour check overstated how flat the wet-only histogram is); salt-and-pepper explanation at F08. *Version 3:* Part B results added (§8, F12–F17, and point 6 in §1). *Version 2:* each figure now has its key takeaways; F02 no longer shows the bilinear bar (its
ratio is now a table in §5); §3 no longer claims that the validation loss shows convergence; the variance range in §1
now includes pr.

**Naming used in this report and its figures** (convention of 1 Dec 2026):

| name | meaning |
|---|---|
| **pmf** / **imf** | perfect / imperfect model framework: trained with coarsened EUROCITIES (pmf) or with the real EUR-12 run (imf) as 12.5 km input |
| **det** | deterministic model (step 6a): one field per hour; **det_pmf**, **det_imf** |
| **dif** | diffusion model (step 6b): an ensemble of members; **dif_pmf** (= run 6b-1, `diff6b_x_perfect`), **dif_imf** (= run 6b-2, `diff6b_x_parent`) |
| **memb** | one ensemble member, e.g. "dif_imf memb" |
| **dif_pmf_on_parent** | the pmf-trained diffusion model applied to EUR-12 data (§9, run `diff6b_xperf_on_x_parent`) |
| **bil_pmf** / **bil_imf** | bilinear interpolation of the pmf input (coarsened EUROCITIES) / of the imf input (EUR-12) to 2.5 km |
| **target** | EUROCITIES at 2.5 km |

Each dif model is always compared with the det model of the same framework (dif_pmf with det_pmf, dif_imf with det_imf).

## 1. In short

- The diffusion downscaler beats the det model on the same hours for **every variable and both inputs**.
  The ensemble's CRPS is 0.61–0.78 of the det MAE, i.e. 22–39 % lower error in the ensemble sense.
- The det blur is gone. Single members keep 91–110 % of the target's 5–10 km variance with pmf (pr 78 %),
  and 76–97 % with imf (pr 73 %), against 16–69 % for det_imf (pr 6 %).
- The imf drizzle problem of det is fixed. Wet-hour frequency is 9.8 % (target 9.1 %, det
  18.1 %), and the rain amount per wet hour is 1.00 mm/h (target 1.10, det 0.52).
- **Main weaknesses (the baseline to improve on):**
  1. dif_imf memb are too alike: spread–skill 0.61–0.87, with 1 = calibrated. Mostly this is
     a large-scale parent–EUROCITIES difference that the members cannot represent (§6.3).
  2. Heavy rain is too weak with imf: q99.9 6.76 vs 8.44 mm/h.
  3. Rain cells are too fragmented with imf: 48.7 cells per hour of 244 km², against 32.2 of
     349 km² in the target.
  4. Both runs produce trace drizzle (below 0.1 mm/h) where the target is dry.
  5. Some checkpoints in the middle of training were clearly worse, so training is unstable.
  6. **Part B, most important for the ensemble:** with imf the members jump from hour to hour (2–3× the target's
     hourly change), because every hour is drawn independently. Daily Tmax is then 0.7 K too warm, Tmin 1.0 K too cold,
     rural tropical nights drop by a third, and heavy daily rain totals are 40 % too low (§8). pmf is not affected.
- 20 sampler steps are as good as 40, at half the cost (§8.1).
- **Conceptual insights:**
  1. **Not all of the parent–EUROCITIES difference is unlearnable, and the ensemble design depends on which part.**
     EUROCITIES is driven by EUR-12 but computes its own weather inside its domain, so at any hour its large-scale
     weather differs a little from EUR-12's (e.g. 1013 instead of 1012 hPa in Milan). This "drift" has three parts:
     - *The fixed part* (the same in most hours, e.g. EUROCITIES ≈0.26 K warmer than EUR-12 over 2018–2021): learnable,
       and learned. The tas bias drops from −0.35 K in the input to −0.21 K.
     - *This hour's part* (today the low is 1 hPa weaker in EUROCITIES, tomorrow perhaps 1 hPa deeper): not learnable
       by any model, because the 12.5 km input holds no information on it. This is the drift floor of §6.3 (≈115 Pa
       for psl, ≈1.2 K for tas).
     - *The typical size of this hour's part* (usually within about ±1 hPa): learnable, but only as uncertainty, i.e.
       as large-scale differences between members.

     This applies only to a parent-type input (imf, and later GCM-driven runs). With pmf the input *is*
     EUROCITIES' own large scale, so there is no drift and no floor (psl: spread 0.6 Pa, error 2 Pa). A model trained
     on pmf and applied to a real parent meets no drift, but an input whose statistics differ from those it was
     trained on.

     The design choice is what to do with the typical size of the drift:
     - *A: members agree on the large scale.* The ensemble answers "given this large-scale weather, what does the
       2.5 km detail look like?". Against EUROCITIES it looks over-confident (the drift floor is in the error, never
       in the spread). It is the natural choice for downscaling GCM runs, whose large scale should not be changed, and
       the large scale stays steady from hour to hour.
     - *B: members also differ on the large scale* (each shifted by about ±1 hPa / ±1 K). The ensemble then includes
       the regional model's own internal variability and can be calibrated against EUROCITIES. But because every hour
       is sampled separately, each member gets a new random shift every hour, while real drift changes over days.
     - *Now:* the imf model sits between A and B (psl spread–skill 0.61, not 0). The part of the drift it
       represents is redrawn every hour, which is the most likely cause of the jumpy dif_imf memb of Part B
       (2–3× the target's hourly change, Tmin 1 K too cold, a third of rural tropical nights lost). A is the safe
       choice with per-hour sampling; B only makes sense after time-coherent sampling (6c).
     - *Separate from this choice:* the members' mean bias (psl −36 Pa, uas +0.13 m/s, larger than the input's
       −19 Pa and +0.006 m/s) is an error the model makes itself and must be fixed in either case.
  2. **Option A comes almost for free with a pmf-trained model; it then keeps the parent's 12.5 km climate (§9).**
     The dif_pmf model (trained on coarsened EUROCITIES) was run on real EUR-12 input (dif_pmf_on_parent). Its members
     follow the input's large scale, are coherent in time (hourly change 1.05–1.37× the target, against 1.54–3.44× for
     dif_imf), add no bias of their own, and give realistic rain frequency, intensity and wet spells: the model learned
     from EUROCITIES both light rain → light rain and light rain → showers, and EUR-12's 12.5 km rain climate is close to
     coarsened EUROCITIES' (wet cells 10.2 vs 9.7 %). EUROCITIES is not the truth, so differences between EUR-12 and
     EUROCITIES at 12.5 km are not errors as such; what the emulator should add are the processes that only the 2.5 km
     run resolves (convection-permitting rain, resolved cities, steep terrain). Measured against that aim:
     - EUR-12's 12.5 km temperature climate is kept, e.g. its warmer nights in the JJA block (daily Tmin +0.83 K vs
       EUROCITIES, from the input's +1.12 K). Under option A this is intended.
     - The urban effect is only partly added. The model adds the urban warming *inside* the 12.5 km cell (≈ +1 K at
       night), but the warming of the city's 12.5 km cell itself, which EUROCITIES gets from resolving the city, was always
       already in the coarsened training input, so the model never learned to add it. EUR-12, with a weak urban
       scheme at 12 km, carries less of it, so night UHI is 0.6–0.8 K weaker than EUROCITIES' in Lyon, Turin and
       Marseille and the city–rural difference in tropical nights disappears (0.1 vs 1.7 nights). This is a training-set
       artefact, not a parent error, and the city-free coarsening of §10 targets exactly this.
     - It produces 1.2–1.45× EUROCITIES' 5–10 km variance for wind, psl and huss, probably because EUR-12 wind has more
       50–200 km structure than coarsened EUROCITIES (§10).
     - Hour by hour it matches EUROCITIES less well than det_imf (CRPS / MAE det_imf 0.93–1.33; spread–skill 0.14–0.23).
       Most of this is the drift that no time-coherent model can know; it is not a target for improvement (§10).

     So with the *standard* coarsening there is a trade-off: pmf gives time coherence and the parent's climate, imf gives
     the full urban signal and better hour-by-hour agreement but jumpy members. §10 lists the fixes that may remove this
     trade-off and how well we expect each to work.

## 2. What was trained

| | dif_pmf `diff6b_x_perfect` | dif_imf `diff6b_x_parent` |
|---|---|---|
| Input (12.5 km) | coarsened EUROCITIES (the "perfect" parent) | the real EUR-12 ERA5-driven run (the "imperfect" parent) |
| Target (2.5 km) | EUROCITIES (ALARO1-SURFEX-TEB), walps256 sub-domain, 256×256 px = 640×640 km | same |
| Model | Anemoi-D2 graph transformer, 512 channels, 16 layers, 8 heads, 62 M parameters (the same network as det) | same |
| What it predicts | fine-scale residual y − M·x (M·x = bilinear interpolation of the input) | same |
| Training | low-noise diffusion stage (EDM; noise level per sample ~ lognormal, median 0.3), 2018–2021, 20 epochs (87,600 steps × 8 samples), 8 GPUs, lr 1e-3 cosine | same |
| Cost | ≈48 GPU-h | ≈48 GPU-h |
| Sampling | 40 Heun steps, one sampler call per memb, ≈7.5 s per memb-hour per GPU-die | same |

The det deterministic model (same network, trained to predict one "average" residual) is the **twin** used as reference.
All scores compare dif with det and with bilinear interpolation on **exactly the same hours and pixels**.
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

**How to read F01:** lower is better in the top row; 1 means as good as det. In the bottom row, 1 means a calibrated
spread. pmf improves smoothly, except for pr at epoch 12. imf jumps strongly in the first half (psl
CRPS 2.45× the det error at epoch 8, pr 2.93× at epoch 12) before settling. So single mid-training checkpoints can be
poor. Averaging the weights over recent steps (EMA) is a candidate for 6c.

**Key takeaways F01:**
- pmf beats det for every variable from epoch 6 on; imf only from epoch 14 on.
- pmf's spread is close to calibrated from epoch 10 on (except pr, ≈0.8). imf's spread–skill rises
  steadily, from 0.2–0.6 to 0.55–0.85, and is still rising at epoch 20: calibration gains most from training.
- Both runs are best at the last epoch. Part of this gain may come from the learning rate dropping to almost zero at
  the end, not from more training as such; only a run with a longer schedule can show whether more epochs help.

## 4. The scores and how to read them

| score | what it measures | how to read it |
|---|---|---|
| **MAE**, **RMSE** | mean absolute / root-mean-square difference with the target, per pixel and hour | for one deterministic field (det, bilinear); lower = better |
| **CRPS** (fair version) | the ensemble version of MAE: mean distance of the memb to the truth, minus half the mean distance between memb | same units as the variable; for a single value it *equals* the MAE. So **CRPS dif / MAE det < 1 means the ensemble beats det**. It rewards memb that are close to the truth *and* a spread of the right size |
| RMSE of the ensemble mean | accuracy of the average of the memb | with only 4–5 memb the mean still carries noise, so slightly above det is expected |
| MAE of 1 dif memb | one memb used as if it were a deterministic forecast | always worse than det (a sharp field in a slightly wrong place is penalised twice); not a fair comparison, shown for completeness |
| **spread–skill** | memb' spread (corrected for the small number of memb) / error of their mean | **1 = the spread is a trustworthy error estimate**; < 1 memb too alike (over-confident); > 1 too different |
| **rank histogram** | where the truth falls among the sorted memb (rank 1 = below all, M+1 = above all) | flat = calibrated; U-shape = truth often outside the ensemble (too little spread); slope = bias |
| **spread–error diagram** | hours/pixels grouped by how much the memb disagree; per group the real error | points on the diagonal = when memb disagree more, the error really is larger; a constant offset = an error the memb never "see" |
| **spectral ratio** | variance of a field at each wavelength / the same for the target | 1 = right amount of detail at that scale; < 0.5 = that scale is effectively missing. The **effective resolution** is the shortest wavelength down to which the ratio stays ≥ 0.5 |
| variance kept 5–10 km | the spectral ratio summed over 5–10 km wavelengths | the most direct "blur" number: 1 = sharp as the target |
| pr: wet-hour frequency / intensity / quantiles | share of hours ≥ 0.1 mm/h; mean rain in those hours; distribution tails (q99.9 = exceeded in 0.1 % of pixel-hours) | drizzle shows up as too many wet hours with too little rain; weak extremes as low quantiles |
| pr: FSS | for a threshold (0.1/1/5 mm/h), how well the *area* above it matches the target inside windows of 2.5–162 km | 1 = perfect; above ≈ 0.5 = useful at that scale; increases with window size |
| pr: rain cells | connected areas ≥ 1 mm/h: number per hour and mean size | measures whether rain is organised like in the target |

## 5. Overall skill (even months of 2022, 252 hours, 4 members)

![F02: overall skill relative to det](../eval/baseline_6b/figures/F02_skill_summary.png)

| var | run | CRPS / MAE det | RMSE ens. mean / RMSE det | spread–skill | 5–10 km variance kept: memb (det) | mean bias memb (det) |
|---|---|---|---|---|---|---|
| huss [g/kg] | dif_pmf | 0.69 | 1.13 | 1.04 | 1.10 (0.69) | 0.000 (0.000) |
| huss [g/kg] | dif_imf | 0.70 | 1.04 | 0.84 | 0.97 (0.38) | -0.014 (0.056) |
| pr [mm/h] | dif_pmf | 0.74 | 1.22 | 0.81 | 0.78 (0.64) | 0.0002 (0.0010) |
| pr [mm/h] | dif_imf | 0.64 | 1.09 | 0.72 | 0.73 (0.06) | -0.0020 (0.0052) |
| psl [Pa] | dif_pmf | 0.69 | 1.14 | 0.89 | 0.95 (0.87) | -0.0 (-0.0) |
| psl [Pa] | dif_imf | 0.78 | 1.08 | 0.61 | 0.83 (0.55) | -36.0 (-21.7) |
| tas [K] | dif_pmf | 0.61 | 1.03 | 0.97 | 0.98 (0.90) | 0.000 (-0.000) |
| tas [K] | dif_imf | 0.71 | 1.05 | 0.73 | 0.95 (0.69) | -0.220 (-0.213) |
| uas [m/s] | dif_pmf | 0.67 | 1.11 | 0.97 | 0.93 (0.83) | 0.000 (-0.000) |
| uas [m/s] | dif_imf | 0.64 | 1.03 | 0.85 | 0.77 (0.16) | 0.131 (0.025) |
| vas [m/s] | dif_pmf | 0.67 | 1.12 | 0.97 | 0.91 (0.82) | 0.000 (-0.000) |
| vas [m/s] | dif_imf | 0.64 | 1.04 | 0.87 | 0.76 (0.16) | 0.035 (0.024) |

**How to read F02.** Each run is compared with **its own det**: the det model trained and evaluated
with the same input (dif_pmf with det_pmf, dif_imf with det_imf). Every bar is a ratio to that twin; below the
black line at 1 the dif ensemble is better. The left and right panels can therefore not be compared in absolute terms:
the det error with imf is much larger (tas MAE 1.02 K against 0.19 K with pmf).

**Key takeaways F02:**
- **Green (CRPS / MAE det), the headline:** the ensemble beats the det model of its framework by 22–39 % for every variable and both inputs.
- **Purple (RMSE of the ensemble mean):** 3–22 % worse than det. det is trained to minimise exactly this kind of error,
  and the mean of only 4 members still contains member noise. Expected, not a weakness (§4).
- **Dark grey (MAE of 1 dif memb):** 15–43 % worse than det. A single sharp member is punished twice for detail that is
  realistic but slightly misplaced. This is why single-field MAE/RMSE are the wrong yardstick for a generative model.

**Context: how much det itself gained over interpolation.** The ratio MAE bil / MAE det is 1.6–4.5 with pmf
but only 1.0–1.7 with imf. With pmf, the bilinear error is only the missing fine-scale detail, which det
largely recovers. With imf, most of the error is the parent-vs-EUROCITIES difference, which no downscaler can
remove; this is the same "drift floor" as in §6.3.

| MAE bil / MAE det | huss | pr | psl | tas | uas | vas |
|---|---|---|---|---|---|---|
| pmf | 2.11 | 1.64 | 3.51 | 4.45 | 2.89 | 2.95 |
| imf | 1.19 | 1.01 | 1.14 | 1.67 | 1.22 | 1.28 |

- **Bias:** dif_imf memb are on average 0.22 K too cold, like det, and psl is 36 Pa too low (det: 22 Pa).

## 6. Where, when and how well calibrated

### 6.1 Regions and seasons

![F03: regional skill and spread–skill; regions overlap](../eval/baseline_6b/figures/F03_regions.png)

**Key takeaways F03 (regions and distance from the domain edge):**
- The gain over det is broad: CRPS / MAE det is 0.45–0.82 in every region and edge band, for both runs. There is no
  region where dif is worse than det.
- Largest gains: imf wind over the mountains (0.45/0.47 for uas/vas against 0.64 domain-wide; det was very smooth
  there) and pmf tas over the sea (0.49).
- Smallest gains: imf tas in cities (0.75).
- Distance from the domain edge hardly matters, so the edges of the walps256 sub-domain do not hurt. imf spread is
  in fact closest to calibrated within 10 km of the edge (0.71–0.97).
- Spread–skill (bottom): pmf ≈1 everywhere except pr (0.62 over sea, 0.67 in cities). imf is below 1 in
  every region, worst for psl over the sea and coast (0.53/0.56) and tas in cities (0.69).

![F04: by season and hour of day](../eval/baseline_6b/figures/F04_seasons_hours.png)

**Key takeaways F04 (seasons and hours of day):**
- pmf: the gain over det is about the same in every season and at every hour (ratios 0.60–0.77). pr gains least
  in spring and summer (0.77/0.76), the convective seasons.
- imf: smallest gains for psl in winter (0.92), when the large-scale drift dominates and there is little
  fine-scale pressure detail to add, and for tas in summer (0.78). Largest: pr in autumn (0.51).
- imf spread–skill (dots) is lowest for psl in winter, spring and summer (≈0.55–0.63, summer worst) and at every
  hour (≈0.6). In autumn psl reaches 0.84 and pr is the lowest (0.70).
- There is no strong dependence on the hour, but only 00/06/12/18 UTC were sampled; Part B covers every hour.

![F07: CRPS dif / MAE det per pixel; black line = coast](../eval/baseline_6b/figures/F07_maps_crps_ratio.png)

**Key takeaways F07 (gain per pixel):**
- pmf: blue (0.5–0.8) almost everywhere. tas gains most over the sea; pr is speckled with red dots, single
  heavy-rain events in which the members put the rain in the wrong place (252 hours give few events per pixel).
- imf: the gain follows the terrain. Wind (uas) gains most along the Alpine arc (dark blue band); tas and huss
  gain less in the Po plain and the lowlands than over the Alps. No part of the domain is systematically red.

### 6.2 Is the spread trustworthy? (calibration)

![F05: rank histograms](../eval/baseline_6b/figures/F05_rank_histograms.png)

**pmf** is close to calibrated for tas, wind, psl and huss: flat rank histograms, spread–skill 0.89–1.04.

**imf** is over-confident (spread–skill 0.61–0.87):
- psl has a clear U-shape tilted to the right: the truth is often *above* all 4 members.
- tas has too many ranks 5 in cities and mountains (≈1.3–1.4×): there the target is warmer than every member.

**pr in both runs** shows a peak at rank 1 (F18, left). The cause is **trace drizzle** made by the diffusion noise
(all 252 hours, both runs):
- Where the target is exactly 0 mm/h (49 % of pixel-hours), all 4 members are still above 0 in 42 % (pmf) and
  43 % (imf) of the cases. The members' values there are tiny: the largest member stays below 0.1 mm/h in 99.7 % of dry pixel-hours
  with pmf and in 90 % with imf (F18, right). In those pixel-hours the target ranks below every member, so rank 1 fills up.
- Splitting at exactly 0 is not clean either: the target has its own trace values (between 0 and 0.05 mm/h) where
  members are clipped to 0, which puts the target above all members (rank 5 ≈ 1.5–1.6 in the "target > 0" curves).
- With one common dry threshold, values < 0.05 mm/h set to 0 in members **and** target, the rank histograms are flat:
  0.996–1.004 (pmf) and 0.989–1.021 (imf) (F18, third panel). The pr spread is therefore calibrated; only
  the trace amounts are wrong. A small threshold, or the pr transform planned for 6c, removes it.

![F18: pr rank histograms and trace drizzle](../eval/baseline_6b/figures/F18_pr_rank_drizzle.png)

**Key takeaways F05:**
- pmf: flat for every variable except pr, so its spread is trustworthy.
- imf psl: the right-hand end (rank 5) is 1.7–2.3× too frequent and rank 1 is slightly low. The truth is often
  above all members: too little spread plus the low pressure bias (−36 Pa).
- imf, two smaller regional signals over the sea: huss rank 5 is high (1.33; the sea air is moister than every
  member) and uas rank 1 is high (1.27; members blow too strongly from the west, matching the +0.13 m/s uas bias).

![F08: spread–skill per pixel](../eval/baseline_6b/figures/F08_maps_spread_skill.png)

**Key takeaways F08 (spread–skill per pixel):**
- pmf: white to light orange (≈1–1.2) almost everywhere, so calibrated or very slightly too wide. huss is a bit
  too wide over land, matching its slightly too strong small-scale variance (§6.4); pr is salt-and-pepper.
- **Why pr looks like salt-and-pepper:** each pixel's ratio rests on only ≈23 wet hours (9 % of 252). A handful of
  heavy-rain hours dominate both its error and its spread, and neighbouring pixels see different events. The ratio
  therefore jumps from pixel to pixel (< 0.4 to > 1.6) by chance. The pattern is sampling noise, not geography: only
  domain or regional averages are meaningful (pmf pr 0.81). A pr map would need many more hours or averaging
  over larger windows.
- imf: tas, huss and uas are purple (≈0.6–0.8) over the whole domain, not in particular places. Under-dispersion
  that is uniform in space fits a large-scale cause, the drift floor of §6.3, rather than a local model error.

### 6.3 Why the dif_imf memb are too alike: the "drift floor"

![F06: spread–error diagram (10 groups by spread)](../eval/baseline_6b/figures/F06_reliability.png)

**How to read F06:** all pixel-hours are sorted into 10 groups by how much the members disagree (x axis). For each
group, the y axis gives the real error of the ensemble mean. On the diagonal, the members' disagreement is a
trustworthy error bar. Above it, the error is larger than the members admit.

**Key takeaways F06:** pmf lies on the diagonal for every variable. The imf curves run parallel to the
diagonal but shifted upwards: an error that is there even when the members agree. This offset is large for psl
(≈115 Pa) and tas (≈1.2 K), smaller for huss (≈0.6 g/kg) and small for the winds (≈0.3 m/s).

**Plain explanation.**
1. EUROCITIES is a separate model run. Inside its domain it develops its own weather and drifts slightly away from
   the parent run that drives it: a low may be ~1 hPa deeper or a little shifted, a valley ~1 K colder or warmer.
   (This is the phase-locking result of the dataset work.)
2. With **imf**, the difference between input and truth therefore has two parts:
   - (a) the fine-scale detail that a 12.5 km field cannot carry. This is what downscaling should add, and what the
     members vary.
   - (b) the large-scale drift between the two runs. The input carries no information about it, so all members
     share the same large scale (they are all built on the same M·x). The drift is part of the error, but not of
     the spread.
3. The spread–error diagram shows exactly this:
   - imf psl: in the group where the members agree most (they differ by only 23 Pa), the real error of
     their mean is still 115 Pa. In the group where they disagree most (147 Pa), it is 155 Pa.
     So about 115 Pa of error is always there and never shows up as spread.
   - imf tas: the same picture, with members differing by 0.30 K while the error is 1.17 K.
   - pmf has almost no such floor (psl: spread 0.6 Pa → error 2 Pa), because there the input *is* EUROCITIES' own large scale.

**What it means.**
- For scoring against EUROCITIES, imf ensembles will look over-confident as long as the members only vary fine scales.
- Whether the spread *should* include the drift is a design question (discussed on 19 Nov). For downscaling a GCM-driven
  12.5 km run, the drift is a property of the training pair, not real downscaling uncertainty. Learning it as spread would
  redraw weather the input already fixes, and independently every hour.
- **Ways forward:**
  1. Report the floor separately: score dif_imf memb against EUROCITIES *and* against how well the input matches EUROCITIES at large scales.
  2. The hybrid run (dif hybrid (6b-3), already training) and the high-noise fine-tune (6b-4) can change how much large-scale residual the members produce.
  3. A large-scale correction of the parent before downscaling (e.g. quantile mapping) is an alternative.

### 6.4 Realism of single members: how much detail

![F09: spectral ratio member/target, det and bilinear](../eval/baseline_6b/figures/F09_spectra.png)

**Key takeaways F09:**
- **Effective resolution.** It is 5 km (the grid limit) for all members, for every variable except imf pr.
  - imf pr is "not defined" only because its large scales, which come from the parent, already fall below 0.5 of the target.
  - The detail that dif adds there is large: 73% of the target's 5–10 km variance, against 6% for det.
- **pr in both runs:**
  - 30–40 % *too much* power below ~5 km;
  - 20–40 % *too little* at 10–100 km.
  - Rain is speckled at grid scale and not organised enough at the scale of showers (see §7).
- **huss with pmf:** slightly too much small-scale variance (1.10 at 5–10 km).
- **det for comparison (dark grey):** with imf, det loses half or more of the variance below 50–100 km for wind, huss and pr;
  this is the det blur that dif removes.
- **Large scales with imf:** at 100–600 km the pr ratio is only ≈0.3–0.5 for members, det and bilinear alike:
  EUR-12 rain has about half the large-scale variance of EUROCITIES, and no downscaler adds that back. For the winds,
  bil_imf has *too much* variance at 50–200 km (1.2–1.5); det and dif bring it back to ≈0.9.

## 7. Precipitation

![F10: pr quantiles, wet-hour frequency and intensity per region](../eval/baseline_6b/figures/F10_pr_distribution.png)

**Key takeaways F10:**
- **Quantile–quantile (left):** dif_pmf memb follow the target from the median up to q99.99. dif_imf memb
  follow it up to ≈q99.9 and are then slightly low (15.1 vs 17.4 mm/h at q99.99). det_imf is far too high in the
  drizzle range and far too low in the extremes (7.0 mm/h at q99.99).
- **Wet-hour frequency (middle):** det_imf has about twice the target's wet hours in every region. The dif memb
  match the target to within about 1 percentage point everywhere, mountains included.
- **Intensity (right):** dif_pmf memb match in every region; dif_imf memb are ≈10 % too weak everywhere;
  det_imf gives about half the target intensity.

![F11: FSS and rain-cell sizes](../eval/baseline_6b/figures/F11_pr_structure.png)

**How to read F11:** the three FSS panels are for the thresholds 0.1, 1 and 5 mm/h. Each curve gives how well the
rain area above the threshold matches the target, as a function of window size (x axis, 2.5–162 km). The dotted line
is the "useful" level. The right panel counts rain cells (connected areas ≥ 1 mm/h) per hour by size class.

**Key takeaways F11:**
- pmf (solid) is close to 1 everywhere: with the right large-scale rain as input, the position is right too.
- imf at 1 mm/h: members are below det at small windows (0.32 vs 0.42 at 2.5 km) and catch up at ≈100 km. This is
  the double penalty of a sharp, slightly misplaced cell, not worse placement.
- imf at 5 mm/h: members are better than det and bilinear at every window (0.43 vs 0.29 at 162 km), but no curve
  reaches the useful level. Heavy-rain *placement* is not reliable at any scale with imf input.
- Cell sizes: the members' large cells (> 65 px) are about right; dif_imf memb have about twice the target's
  number of the smallest cells (1 px = 6.25 km²). This is the grid-scale speckle also seen in the spectra (F09).

| pr (even months) | target | dif_pmf memb | det_pmf | dif_imf memb | det_imf | bil_imf |
|---|---|---|---|---|---|---|
| wet hours ≥ 0.1 mm/h [%] | 9.1 | 9.2 | 9.3 | 9.8 | 18.1 | – |
| mean wet-hour intensity [mm/h] | 1.10 | 1.10 | 1.08 | 1.00 | 0.52 | – |
| q99.9 [mm/h] | 8.44 | 8.36 | 8.36 | 6.76 | 4.12 | 7.12 |
| q99.99 [mm/h] | 17.42 | 16.34 | 16.55 | 15.06 | 6.95 | 11.69 |
| rain cells ≥ 1 mm/h per hour | 32.2 | 34.7 | 25.2 | 48.7 | 14.9 | 3.0 |
| mean cell size [km²] | 349 | 325 | 445 | 244 | 611 | 3910 |
| FSS ≥ 5 mm/h, 162 km window | – | 1.00 | 1.00 | 0.43 | 0.29 | 0.32 |

**Summary of the table:**
- **pmf** reproduces the rain climatology almost perfectly: frequency, intensity, tails and cell counts.
- **imf:**
  - the members fix the det drizzle;
  - heavy rain gains a lot over det but stays ~20 % too weak in the q99.9;
  - rain falls in too many, too small cells.
- **FSS (where the rain is):**
  - for light and moderate rain, dif_imf memb score lower than det at small windows. This is the double penalty of a sharp cell placed slightly wrong.
  - for heavy rain (≥ 5 mm/h) they are clearly better than det and bilinear at every scale.

## 8. Part B: continuous 14-day blocks (every hour, 5 members)

Part A uses scattered hours (4 per day, every 3rd day), so it cannot judge **sequences**. Part B sampled **every hour**
of four 14-day blocks of 2022 with 5 members, for both runs, with det and bilinear on the same hours (1,344 hours per
run, ≈8.5 GPU-h per run). The blocks were chosen objectively from the target (rule D6b-12, fixed before any score):

| block | dates (2022) | why |
|---|---|---|
| DJF | 6–19 Jan | coldest 14 days of the winter (valley cold pools, inversions) |
| MAM | 20 Mar–2 Apr | wettest 14 days of the spring |
| JJA | 23 Jul–5 Aug | hottest 14 days of the summer (heatwave) |
| SON | 9–22 Nov | wettest 14 days of the autumn |

**The main finding of Part B:** every hour is sampled independently. With pmf this does no harm. With imf
the members **jump from hour to hour** (2–3× the target's hourly change), and this spoils everything built from
sequences: daily Tmax/Tmin, tropical nights, daily rain totals and wet spells. Fixing this is the first priority for 6c,
because the Eurocities ensemble is meant for exactly such indices (heat index, tropical nights).

### 8.1 Scores per block and 20 vs 40 sampler steps

![F12: CRPS / MAE det and spread–skill per block; 20 vs 40 steps](../eval/baseline_6b/figures/F12_blocks_steps.png)

**How to read F12:** left and middle as F04 (bars = CRPS / MAE det, dots = spread–skill), now for the four blocks with
every hour and 5 members. Right: CRPS with 20 sampler steps divided by CRPS with 40 steps, on the JJA block.

**Key takeaways F12:**
- The hourly blocks confirm Part A: CRPS / MAE det is 0.60–0.76 for pmf and mostly 0.54–0.82 for imf,
  with pmf spread–skill 0.83–1.06.
- One exception: **imf psl in the SON block is worse than det (1.06)**, with spread–skill 0.35 (MAM: 0.82 and
  0.38). These are the two wettest blocks; the drift floor (§6.3) is largest in such active synoptic weather.
- **20 steps are as good as 40** (CRPS ratio 0.996–1.002 for every variable and both runs), at half the cost:
  3.7 instead of 7.6 s per member-hour. 20 steps can be the default for the ensemble.

### 8.2 Time coherence

![F13: lag-1 h autocorrelation of the fine-scale part and hour-to-hour change](../eval/baseline_6b/figures/F13_time_coherence.png)

**How to read F13:**
- **Left:** how similar the fine-scale part (field − bilinear) is from one hour to the next (1 = identical,
  0 = unrelated). The black bar is the target relative to the pmf input.
- **Right:** the typical hour-to-hour change of the full field, divided by that of the target (1 = as jumpy as the
  target).

**Key takeaways F13:**
- **pmf** members change from hour to hour almost like the target (1.00–1.10). Their fine-scale part is somewhat
  less persistent than in the target (e.g. huss 0.46 vs 0.64), but the full field moves realistically.
- **imf** members are **2–3× too jumpy**: huss 2.96, psl 2.66, vas 2.00, uas 1.98, tas 1.75, pr 1.23. Their
  fine-scale part is much less persistent than that of det_imf (huss 0.33 vs 0.93, tas 0.59 vs 0.94).
- **Why only imf:** with pmf the residual to be added is small and mostly fixed by the input, so
  independent draws hardly differ. With imf the members also produce a large uncertain part (the parent's
  mismatch), and this part is drawn anew every hour.
- det_imf is too *smooth* in time instead (wind 0.53, pr 0.28).

![F16: hourly series at one pixel](../eval/baseline_6b/figures/F16_timeseries.png)

**Key takeaways F16 (one pixel, raw members):**
- tas in Milan centre, JJA block: dif_pmf memb lie on the target. dif_imf memb jitter by about ±1–2 K from
  hour to hour around a correct daily cycle.
- pr at the highest mountain pixel, SON block: dif_pmf memb follow every target event. dif_imf memb produce
  rain in the right periods but as short spikes (up to ≈10 mm/h) instead of continuous rain.

### 8.3 Daily extremes, threshold nights and daily rain

![F14: daily Tmax/Tmin errors, daily pr quantiles, wet-spell length](../eval/baseline_6b/figures/F14_daily_extremes.png)

**How to read F14:** first two panels: distribution of the error of daily Tmax and Tmin per pixel (all 56 block days,
65,536 pixels). Third: quantiles of daily rain totals (model vs target, q50–q99.9). Fourth: mean length of a wet spell
(consecutive hours ≥ 0.1 mm/h).

**Key takeaways F14:**
- **pmf:** Tmax/Tmin errors are narrow (RMSE 0.41/0.47 K; bias +0.07/−0.12 K). Daily rain quantiles match up to
  q99.9 (79.8 vs 80.3 mm/day). Wet spells are a little short (5.6 vs 6.2 h).
- **imf: daily Tmax is +0.70 K too warm and Tmin −0.98 K too cold** (det: −0.37/−0.05 K). Most likely
  cause: the maximum or minimum of 24 independently jittered hours picks the extreme jitter. det has no such bias.
- **imf daily rain:** the heavy daily totals are too low (q99.9 47.6 mm/day vs 80.3; det 62.0). Hourly rain that is
  placed anew every hour does not add up at one pixel.
- **imf wet spells** are far too short and too many: 2.3 h vs 6.2 h, 66 vs 30 spells per pixel (det: 9.7 h, too
  long).

![F17: tropical and frost nights per pixel, city / rural / mountain](../eval/baseline_6b/figures/F17_threshold_nights.png)

**Key takeaways F17 (from daily Tmin in UTC days, nights per pixel in the 14-day block):**
- **pmf** reproduces the counts exactly: tropical nights (JJA) city 11.7 / rural 10.0 (target 11.7 / 10.0);
  frost nights (DJF) city 8.9 / rural 11.8 / mountain 13.8 (target 8.8 / 11.7 / 13.7).
- **dif_imf memb lose tropical nights**: city 10.5, rural lowland 6.8 (−32 %), where det_imf gives 11.3 and
  9.6. They gain frost nights: city 9.1 (det 7.9), rural 12.7 (det 11.8). This is the cold Tmin bias of F14.
- Because rural pixels lose more tropical nights than city pixels, the city–rural difference in tropical nights is
  *inflated* (3.7 vs 1.7 nights in the target). This matters directly for the planned city–rural analysis of heat
  indices.

### 8.4 Urban heat island

![F15: UHI daily cycle for four cities in the hot and the cold block](../eval/baseline_6b/figures/F15_uhi_cycle.png)

**How to read F15:** UHI = mean tas of the city pixels minus mean tas of the rural pixels (D6b-13).
City pixels: urban pixels (urban fraction ≥ 30 %) within 12 km of the city centre, i.e. the urban core, not the whole agglomeration.
Rural pixels: a ring 15–40 km from the city centre (urban fraction < 5 %, land > 50 %, within 150 m of the city's
median height). The 12 km is a distance from the centre and has nothing to do with the 12.5 km input grid. The UHI is shown as a mean daily cycle over the block. Line = mean over the 5 members, shading =
range of the members.

**Key takeaways F15:**
- **pmf** members reproduce the UHI cycle of all four cities within ≈0.1 K, in both blocks, including
  Marseille's negative daytime UHI in summer (−1.41 vs −1.40 K at 15 UTC).
- **imf:** the members' mean follows det_imf, not the target. Examples: Lyon JJA 15 UTC 2.09 K (det 1.98,
  target 1.53); Milan DJF 03 UTC 1.62 (det 1.65, target 1.29). So the UHI error with imf comes from the input,
  not from the diffusion model.
- The member range is a few tenths of a K. For hourly UHI, the jitter of §8.2 is small compared with the input-driven
  error. For counts and extremes it is not (§8.3).

### 8.5 What this means for 6c

1. **Make the members coherent in time.** First a test without retraining: keep the same starting noise for all
   hours of a member and switch off the sampler's churn (fresh noise at every step). Since the input changes slowly
   from hour to hour, the output should then change slowly too (to be tested; the D2 paper samples single times). If that is not enough: noise correlated in time, or
   training with the previous hour as an extra input.
2. **Use 20 sampler steps** as default (same skill, half the cost).
3. Re-score Tmax/Tmin, tropical nights, daily rain and wet spells after 1. These are the target indices of the
   ensemble, so they become part of the standard evaluation.

## 9. Test: dif_pmf_on_parent, the pmf-trained diffusion model on real EUR-12 input (D6b-15)

**Why.** A model trained in the pmf framework never sees the parent–EUROCITIES drift, so its members automatically share the
input's large scale (option A of §1). In use, however, it gets a *real* parent (EUR-12, later GCM-driven runs), whose
12.5 km fields come from another model run. This test measures what that costs.

**Set-up.** The dif_pmf epoch-20 model (trained on coarsened EUROCITIES) was sampled with EUR-12 input on exactly the
hours of dif_imf: the even months (252 h, 4 members, 40 steps) and the July heatwave block (23 Jul–5 Aug, every hour,
5 members, 20 steps), with the same noise seeds per hour and member, so the comparison is paired. It keeps its own
pmf normaliser, as in a real application. Everything is scored against EUROCITIES, together with dif_imf, det
imf, plain bilinear EUR-12 (what the input itself carries) and, as the unreachable ideal, dif_pmf on its own (pmf) input.
Cost: 1 sampling job of 32 min (≈ 2 GPU-h). Script `scripts/19_xperf_on_parent_6b.py`.

![F19: the pmf-trained model on real EUR-12 input vs the model trained on EUR-12](../eval/baseline_6b/figures/F19_xperf_on_parent.png)

**How to read F19.** Purple = the test (dif_pmf_on_parent), orange = dif_imf (trained on EUR-12), light blue = dif_pmf on its own
input (ideal), dark grey = det_imf, light grey = bilinear EUR-12 (the bare input), black = target. Panels: skill and
calibration (even months); hour-to-hour change; daily Tmax/Tmin error; tropical nights; night UHI (03 UTC) per city
(the last three on the JJA block).

| JJA block unless marked | test: dif_pmf_on_parent | dif_imf | det_imf | bil_imf | target |
|---|---|---|---|---|---|
| CRPS / MAE det, tas / pr (even) | 1.33 / 0.93 | 0.71 / 0.64 | 1 | – | – |
| spread–skill, tas / psl (even) | 0.23 / 0.14 | 0.73 / 0.61 | – | – | 1 |
| mean bias psl / uas (even) | −19.0 Pa / +0.006 m/s | −36.0 / +0.131 | −21.7 / +0.025 | – | 0 |
| hourly change / target, huss / psl / tas | 1.37 / 1.10 / 1.05 | 3.44 / 2.58 / 1.54 | 0.76 / 0.94 / 0.90 | – | 1 |
| daily Tmax / Tmin error [K] | +0.47 / +0.83 | +0.08 / −1.28 | −0.83 / −0.30 | +0.12 / +1.12 | 0 |
| tropical nights, city / rural | 11.4 / 11.3 | 10.5 / 6.7 | 11.3 / 9.6 | 10.5 / 11.5 | 11.7 / 10.0 |
| night UHI 03 UTC, Lyon / Turin / Marseille [K] | 2.18 / 2.05 / 1.29 | 3.28 / 3.31 / 2.08 | 2.95 / 2.72 / 1.82 | 1.20 / 0.75 / 0.39 | 2.78 / 2.88 / 2.10 |
| 5–10 km variance kept, uas / psl / pr (even) | 1.45 / 1.39 / 0.44 | 0.77 / 0.83 / 0.73 | 0.16 / 0.55 / 0.06 | 0 | 1 |
| pr wet hours / intensity / q99.9 (even) | 10.5 % / 0.97 / 7.69 mm/h | 9.8 % / 1.00 / 6.69 | 18.1 % / 0.52 / 4.12 | – | 9.1 % / 1.10 / 8.45 |
| daily pr q99.9 [mm/day] / wet spell [h] | 37.0 / 2.6 | 23.5 / 1.4 | 15.9 / 3.9 | – | 30.6 / 2.3 |

All numbers: [xperf_on_parent_table.md](../eval/baseline_6b/xperf_on_parent/table.md) (LUMI
`eval/baseline_6b/xperf_on_parent/`).

**Key takeaways F19:**
- **Coherent in time, no own bias (option A works).** The members follow the input's large scale: hourly change is
  close to the target's, and the mean biases are exactly EUR-12's (psl −19.0 Pa, uas +0.006 m/s); the member-made bias
  of dif_imf (−36 Pa, +0.13 m/s) is absent.
- **Rain is realistic.** Wet hours, intensity, hourly extremes and wet spells are close to the target. EUR-12's rain
  climate at 12.5 km is close to coarsened EUROCITIES' (wet cells 10.2 vs 9.7 %, intensity 0.91 vs 0.97 mm/h), and the
  model learned light-rain → light-rain as well as light-rain → shower, so no shower excess appears. Daily maxima are
  ≈20 % too high (37 vs 31 mm/day) and there is less 5–10 km rain detail than in the target (0.44).
- **EUR-12's 12.5 km climate is kept.** Daily Tmin is 0.83 K warmer than EUROCITIES in this block because the input
  is (+1.12 K); rural pixels get more tropical nights (11.3 vs 10.0).
- **The urban heat island inherits the parent's 12.5 km city signal.** The model adds about the same urban increment
  inside the coarse cell whatever the input (≈ +1 K at night). The remaining city–rural difference comes from the input,
  and EUR-12 carries less of it than coarsened EUROCITIES (night UHI of the bare input: Lyon 1.20 vs 1.58 K, Turin 0.75
  vs 1.24, Marseille 0.39 vs 0.93). Night UHI is thus 0.6–0.8 K too weak in these three cities (Milan, whose EUR-12 cell
  is warmer, slightly too strong), and the city–rural difference in tropical nights vanishes (0.1 vs 1.7 nights).
- **Over-sharpening of wind, psl and huss** (1.2–1.45× the target's 5–10 km variance): EUR-12 wind has more structure at
  100–640 km than coarsened EUROCITIES (bilinear 1.23), and the model turns it into extra detail.
- **Hour-by-hour skill is lost.** CRPS is 0.93–1.33× the det MAE and spread–skill 0.14–0.23: the members neither apply the
  systematic corrections that det and dif_imf learned from the EUR-12 pairs nor cover the drift.

**What it means.** With the standard coarsening, the pmf route gives a clean, time-coherent ensemble whose large scale
and 12.5 km climate are the parent's — the intended behaviour for GCM downscaling — but it adds only the within-cell
part of the urban effect, because the cell-scale part was always already in the coarsened training input. The imf route
(dif_imf) learns that part (night UHI within ≈0.5 K of EUROCITIES, if anything too strong) but its members are jumpy.
Whether a city-free (parent-like) coarsening or time-coherent sampling removes this trade-off is the subject of §10.

**Caveats.** One summer block, four cities and one year; Tmax/Tmin per UTC day; the city/rural masks are the simple
ones of D6b-13. The same test on the DJF block (cold pools, frost nights) is a cheap extension (≈1 GPU-h).

## 10. Way forward

### 10.1 The trade-off found in this baseline

| | dif_pmf_on_parent (pmf, standard coarsening, on EUR-12) | dif_imf (imf) |
|---|---|---|
| members follow the input's large scale, coherent in time | **yes** (hourly change 1.05–1.37× EUROCITIES') | no (1.54–3.44×; Tmin −1.3 K, rural tropical nights −33 %) |
| urban effect at the scale of the city's 12.5 km cell | **missing** (night UHI 0.6–0.8 K weaker than EUROCITIES' in 3 of 4 cities) | learned (within ≈0.5 K, if anything too strong) |
| fine-scale variance (5–10 km) | wind/psl/huss 1.2–1.45× EUROCITIES' | 0.73–0.97× |
| hour-by-hour agreement with EUROCITIES | low, mostly drift (not a target) | better: learns the systematic part |
| usable for other EURO-CORDEX RCMs | yes in principle (no EUR-12-specific training) | no: learned from ALARO EUR-12 / EUROCITIES pairs |

Two of these are not problems to fix. (1) Hour-by-hour agreement with EUROCITIES on EUR-12 input is limited by the
drift (this hour's difference between two model runs). A time-coherent model that follows its input cannot beat it,
and should not try: this is judged with the scores of §10.3 instead. (2) Keeping the parent's 12.5 km climate is
intended (option A). The parent is not "wrong" where it differs from EUROCITIES; EUROCITIES is a different model, not
the truth. What the emulator must add are the processes only the 2.5 km run resolves: convection-permitting rain,
resolved cities and steep terrain.

The two real problems are therefore: **jumpy imf members**, and **the missing cell-scale urban effect (plus extra wind
detail) of pmf on a real parent.**

### 10.2 Fixes, and how well we expect them to work

1. **Time-coherent sampling (for imf; no retraining).** Now every hour gets new random noise, so the part of the
   residual the model is unsure about (including the drift) is drawn anew every hour. Fix: give each member one noise
   field that it keeps (or lets evolve slowly) from hour to hour, and switch off the sampler's extra noise per step
   ("churn"). Because the input changes slowly, the member then changes slowly too. Two variants:
   - *frozen noise*: the same starting noise for all hours of a member. Simplest; but a member then keeps the same
     random offset (e.g. +1 hPa) for the whole period, which is too persistent;
   - *noise correlated in time*: noise(t) = ρ·noise(t−1) + √(1−ρ²)·new noise, with ρ chosen so the members' hour-to-hour
     persistence matches EUROCITIES' (lag-1 autocorrelation of the fine detail 0.64–0.76 for tas, psl and wind; F13).
   *Expected:* most of the jumpiness of tas, psl and huss should go, and with it most of the Tmax/Tmin bias and the
   lost tropical nights. Less certain for rain: frozen noise could keep showers too long in the same place. This does
   not change what the model learned (the urban signal stays). Cost: ≈2 GPU-h per variant on the July block.
2. **Train imf against a drift-free target.** Replace the large-scale part (> ≈100 km) of the training target by the
   input's (construction in §10.3). The model then learns only what we want from the EUR-12 pairs — the fine detail
   and the systematic small-scale corrections such as the city-cell warming (12.5–25 km, below the cut-off) — and no
   longer learns to spread its members over the large-scale drift. *Expected:* option A by construction, with the urban
   signal kept; combined with fix 1 the most promising imf variant. Limitation: still ALARO-specific. Cost: fine-tune
   from dif_imf, ≈4 epochs, ≈10 GPU-h.
3. **City-free coarsening (for pmf).** Replace the town tile by the nature tile before averaging to 12.5 km
   (x_cityfree = x_grid + f_town·(x_isba − x_teb), for tas and huss). The coarsened input then carries no TEB warming,
   so the model must learn the *whole* urban effect from the 2.5 km urban fraction. *Expected:* recovers most of the
   missing cell-scale UHI (≈0.4–0.55 K at night in Lyon/Turin/Marseille: bil_pmf minus bil_imf) on parents with a weak or no urban scheme
   (EUR-12, many EURO-CORDEX RCMs); a small double count where a parent has a strong urban scheme. Data: tas_isba exists;
   huss_isba is being converted on Tier-1 (`GIS/analysis/ANEMOI_downscaling/pmf_cityfree/`). Cost: new pmf input zarr +
   fine-tune from dif_pmf, ≈10 GPU-h.
4. **Parent-like wind structure (for pmf).** (a) A sharper coarsening for wind and pressure (e.g. taking every 5th
   point instead of the 5×5 mean), which keeps the 25–50 km structure that EUR-12 has and the block mean removes; not
   for rain (totals must be kept). (b) Augmentation: add random fields with the spectrum of "EUR-12 minus coarsened
   EUROCITIES" at 50–200 km to the training input, because there EUR-12 has even more variance than EUROCITIES itself
   (bil_imf 1.23× at 100–640 km), which no filter can produce. *Expected:* partial; the augmentation strength needs
   tuning (too strong → smoother fields or large-scale spread). Cost: ≈10 GPU-h per variant.
5. **Combination test without new training (CPU).** bil_imf + the large-scale part of det_imf's correction + the fine
   detail of the dif_pmf_on_parent members. A quick check of how much a learned 12.5 km correction of the parent would
   give (ALARO-specific).

*In short:* fixes 1 + 2 should give a time-coherent ensemble with the full urban signal for **ALARO-driven** members;
fixes 3 + 4 aim at the same for a **parent-independent** pmf model that can also downscale other EURO-CORDEX RCMs.
Which of the two is the main route depends on the ensemble scope (ALARO-only or all of EURO-CORDEX), still to decide.

### 10.3 Evaluation from now on

Every model is scored on the input it will get in use: pmf models as pmf_on_parent (headline), always shown next to pmf
on its own input (the upper-limit diagnostic). Four kinds of scores:
1. **Statistics over many hours** (primary): distributions, spectra, rain frequency/intensity/spells/cells, hourly
   change, Tmax/Tmin distributions, tropical/frost nights, UHI daily cycle and city–rural contrasts, mean bias per season.
   No hour has to match, only the climate. Needs long periods (all of 2022, every hour; ≈14 GPU-h per model at 20 steps
   and 3 members), because over 14 days the drift does not average out.
2. **Hour by hour against a drift-free target**: does the 2.5 km detail fit the input's large-scale weather?
   Construction: residual r = y − M·x (target minus interpolated input); large-scale part r_LS = low-pass(r, L), with a
   cosine-transform (DCT) filter on the 256×256 domain (no wrap-around at the edges); drift-free target
   y_df = y − r_LS = M·x + (r − r_LS), i.e. the input's large scale plus EUROCITIES' detail. Cut-off L ≈ 100 km for tas,
   psl, huss and wind (where the phase-locking analysis shows the runs drifting apart); for pr a larger L (≈250 km) or
   only scores of kind 1. Checks: averaged to 12.5 km and low-passed at L, y_df equals the input; for pmf on its own
   input y_df ≈ y, so its scores must hardly change. The same y_df is the training target of fix 2.
3. **Hour by hour against EUROCITIES itself**: only to rank models on the same hours; the drift floor is in every value.
4. **Self-consistency**: each member averaged back to 12.5 km vs its input; under option A they should agree at large scales.

### 10.4 Proposed order

| # | step | needs | cost |
|---|---|---|---|
| 1 | drift-free target and self-consistency in `14_evaluate_6b.py`; re-score dif_pmf, dif_imf, dif_pmf_on_parent | CPU | ≈1 h |
| 2 | time-coherent sampling (frozen and correlated noise) for dif_imf and dif_pmf_on_parent, July block, 20 steps | option in `11_sample_2022.py` | ≈2 GPU-h per run and variant |
| 3 | combination test (fix 5) | CPU | ≈1 h |
| 4 | city-free pmf input zarr (walps256, on the TEB-fixed data) and a dif_pmf fine-tune; test on EUR-12 | huss_isba (running) | ≈10 GPU-h |
| 5 | dif_imf fine-tune on drift-free targets, sampled time-coherently | step 1 | ≈10 GPU-h |
| 6 | the best one or two: retrain on `walps256_zarr_2018-2022-tebfix`, high-noise fine-tune 6b-4 (re-test 20/40/80 steps), pr transform or drizzle threshold, weight averaging (EMA) | — | ≈50–60 GPU-h each |
| 7 | full-year 2022 hourly evaluation of the finalists (scores of §10.3) | — | ≈14 GPU-h each |

## 11. Caveats

- **Sample size.** Part A covers 252 hours at 4 synoptic hours, 4 members; Part B four 14-day blocks with 5 members; both only 2022. Small differences (a few %) are within sampling noise.
- **Days in UTC.** Daily Tmax/Tmin and threshold nights use UTC days (local time is UTC+1/+2).
- **Target defects.** These runs were trained and scored on the original EUROCITIES data: the urban tas jumps are *not* removed;
  only the corrupt huss values are masked. The corrected data (TEB 2 m fix) is on LUMI as `walps256_zarr_2018-2022-tebfix.sqsh`
  and is used from the next training round on (§10).
- **Domain.** walps256 is one 640 km sub-domain (W Alps, Po plain, Gulf of Lion); the full domain may behave differently.
- **Regions overlap**, and the city/rural masks are simple (D6b-13), not those of the UHI paper.
- **The det_imf twin** is the last-epoch model, which slightly overfits huss.

## 12. Files

- **Report and figures:** this report = `docs/report_6b_baseline.md` on LUMI (`training_pilot/walps256/diff_2018-2022/`); full-size figures in `eval/baseline_6b/figures/`.
- **All numbers:** `eval/baseline_6b/baseline_6b_metrics_partB.csv` (app: [baseline_6b_metrics_partB.csv](../eval/baseline_6b/baseline_6b_metrics_partB.csv)) and `eval/baseline_6b/baseline_6b_metrics_partA.csv` (app: [baseline_6b_metrics_partA.csv](../eval/baseline_6b/baseline_6b_metrics_partA.csv)).
- **Code:** `scripts/14_evaluate_6b.py` (computation), `16_baseline_figures_6b.py` (figures), `15_choose_blocks_6b.py` (blocks), `13_select_epoch_6b.py` (epoch rule); decisions D6b-10…D6b-14 in `docs/DECISIONS.md`.
