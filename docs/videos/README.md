# Beating-heart videos (final settings, Exp 8)

![types](../figures/4d_heart_types.png)

**Start here:** [all_types_side_by_side.mp4](all_types_side_by_side.mp4) shows six hearts at the same size scale, on the same clock and with the same color scale, 2x slower than real time.

Six types from the **test group** (patients never used for tuning). Error = mean volume error in % of the blood pumped per beat, from the locked test run; a straight line in time is the simple baseline.

| Video | Why this patient | Fullest | Pumped out | Beats/min | Our error | Straight line |
|---|---|---|---|---|---|---|
| [type_weak_and_large](type_weak_and_large.mp4) | lowest % pumped out, largest chamber | 168 ml | 40% | 71 | 3.4% | 6.1% |
| [type_strong](type_strong.mp4) | highest % pumped out | 153 ml | 64% | 73 | 3.5% | 9.0% |
| [type_small](type_small.mp4) | smallest chamber | 73 ml | 58% | 72 | 4.6% | 8.4% |
| [type_fast_worst_case](type_fast_worst_case.mp4) | fastest beat, and our largest error | 77 ml | 48% | 93 | 9.4% | 5.1% |
| [type_slow](type_slow.mp4) | slowest beat | 79 ml | 61% | 62 | 5.9% | 9.0% |
| [type_typical](type_typical.mp4) | median error | 132 ml | 54% | 89 | 3.5% | 6.6% |

Size, % pumped out and heart rate come from the reference (scanner software). "Pumped out" in the videos comes from the two outlined moments and can differ by 1-2 points. **The types are measurements, not diagnoses:** the dataset gives none.

`patient1/2/3_final_settings.mp4`: the patients used for tuning, redone with the final settings (the videos in `docs/figures/` show the older Exp 6-7 settings).

In the single-patient videos the color scale differs between patients; only the side-by-side video uses one common scale.

Data: EchoXFlow (CC BY-NC-SA 4.0); these videos are derived from it and fall under the same license.
