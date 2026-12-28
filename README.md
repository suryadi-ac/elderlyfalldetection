# elderlyfalldetection

> **Release status:** This branch contains the project documentation, dependency list and license. The scripts, CSV files and figures described below are pending upload.

Simulation code for the manuscript on **onset-retention scheduling for conditional inference in skeleton-based fall detection** (stereo-camera edge pipeline, ZED 2i + NVIDIA Jetson AGX Orin).

> **Scope.** This repository evaluates only the *scheduling stage* on deterministic tests and synthetic traces. It does **not** contain a trained classifier, accuracy results, Jetson latency, or power measurements. Trajectory parameters are assumptions and are not calibrated to measured motion.

## Simulation package

| File | Purpose |
|---|---|
| `onset_retention_full.py` | Regression tests, multi-seed stress tests, sensitivity analysis, figures |
| `check.py` | Check the fraction of simulated falls with a closed gate in the final frame (reference value 0.102 for 500 traces) |
| `results/` | CSV files produced by the full run (5 seeds x 500 traces) |
| `figures/` | `fig_A`, `fig_B`, `fig_C` as PDF and 600-dpi PNG |

## Requirements

Python 3, with `numpy`, `pandas`, `matplotlib` (see `requirements.txt`).

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python onset_retention_full.py --quick        # smoke test: 2 seeds x 100 traces
python onset_retention_full.py                # full run: 5 seeds x 500 traces
python check.py                               # final-frame check
python onset_retention_full.py --figs-only    # redraw figures from existing CSV
python onset_retention_full.py --ntu "path/to/skeletons"   # optional NTU calibration
python onset_retention_full.py --abstract abstract_draft.txt  # word count
```

The script first runs deterministic regression tests and prints PASS or FAIL. Expected values:

| Test | Snapshot | Interval | Onset |
|---|---|---|---|
| 100 isolated pulses (admitted / requests) | 55 / 55 | 100 / 145 | 100 / 100 |
| Pelvic descent, 190 eligible traces | 165 / 186 | 190 / 357 | 190 / 190 |

Do not use any other output if the regression reports FAIL.

## Outputs

- `stress_per_seed.csv`: per-seed counts (n, n_open, n_lost, requests, edges, delay)
- `summary_pooled.csv`: pooled loss with 95% Wilson interval, requests (mean, SD over seeds), requests per rising edge
- `sensitivity_open_rate.csv`: gate-opening rate for tau in {200, 300, 400} mm and theta in {30, 45, 60} deg (200 traces per cell, seed 1)
- `fig_A/B/C` (`.pdf`, `.png`)

## Reproducibility

- Trajectories use `default_rng(seed)`; noise uses `default_rng(seed + 10000)`, so trajectories are identical across noise and hysteresis conditions (paired design).
- Seeds: 0 to 4. Trace length 240 frames at 30 fps, stride S = 10.
- Units: heights in mm, angles in degrees, time in frames.
- Record your versions with `python -m pip freeze > requirements-lock.txt`.

## Limitations

Synthetic traces; uncalibrated parameters; clean-signal threshold sensitivity with a single seed; persistent tracking assumed; Wilson intervals treat traces as independent. "Scheduling delay" is not detection latency.

## NTU RGB+D data

Skeleton files are **not** included. Obtain them from the dataset providers under their license, then use the `--ntu` option. NTU coordinates are in the Kinect camera frame, so tilt estimates are approximate.

## Citation

Suryadiputra Liawatimena. *Real-Time Elderly Fall Detection Using Stereo Depth Camera With Spine-Aware Skeleton Graph Convolutional Network on Edge Hardware*. Research manuscript.

## License

[MIT License](LICENSE). The license covers this project and does not grant rights to third-party datasets.
