# Onset retention for skeleton-based fall detection

A change in posture can begin and end between two classifier calls. This simulation compares four ways to schedule inference from a motion gate that tracks trunk tilt and pelvic descent. The proposed edge system uses a ZED 2i stereo camera and an NVIDIA Jetson AGX Orin.

**Scope.** The release tests scheduling on synthetic motion traces. Scheduling delay measures time from a trigger to a request for classification. The simulation does not measure fall detection accuracy, end-to-end device latency or power consumption. No participant recordings, trained models or NTU skeleton files are included.

## Reproduce the results

Run these commands from the repository root with Python 3. The release was checked with Python 3.12, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8.

```bash
python -m pip install -r requirements.txt
python check.py
python onset_retention_full.py
```

[check.py](check.py) reports the fraction of simulated falls with a closed gate in the last frame. The expected value for seed 0 is **0.102** (51 of 500). This is a gate state at one instant. A trigger may have occurred earlier in the trace.

[onset_retention_full.py](onset_retention_full.py) first prints the regression result. Use the outputs only if it prints `RESULT: PASS`. Each table cell below gives admitted traces / requests.

| Deterministic test | Snapshot | Interval | Onset |
|---|---:|---:|---:|
| 100 isolated pulses | 55 / 55 | 100 / 145 | 100 / 100 |
| 190 eligible descents out of 400 | 165 / 186 | 190 / 357 | 190 / 190 |

The full run writes three CSV files and six figure files to the **current working directory**. The archived outputs stay in [results/](results/) and [figures/](figures/). Running with `--quick` uses two seeds and 100 traces per class per condition and overwrites any previous outputs in the working directory.

To redraw the figures from the archived pooled data without repeating the stress tests, start at the repository root.

```bash
python -c "import shutil; shutil.copyfile('results/summary_pooled.csv', 'summary_pooled.csv')"
python onset_retention_full.py --figs-only
```

## Simulation data

| File | Contents |
|---|---|
| [stress_per_seed.csv](results/stress_per_seed.csv) | 800 rows of counts, requests, rising edges and delays by seed, motion class, rule, noise and hysteresis |
| [summary_pooled.csv](results/summary_pooled.csv) | 160 pooled rows with conditional scheduling loss, Wilson 95% intervals, request statistics and delays |
| [sensitivity_open_rate.csv](results/sensitivity_open_rate.csv) | 45 gate-opening rates across five classes, three displacement thresholds and three tilt thresholds |

Each stress-test condition uses seeds 0–4 with 500 traces per class per seed. A trace spans 240 frames at 30 frames per second. Decisions occur every 10 frames. Heights use millimetres, angles use degrees and delays use frames. The trajectory generator uses `default_rng(seed)` and the noise generator uses `default_rng(seed + 10000)` to pair trajectories across conditions.

The clean-signal sensitivity sweep uses 200 traces per cell and seed 1. Trajectories use assumed parameters and continuous tracking. Wilson intervals treat traces as independent.

## Figures

| Figure | What it shows | Files |
|---|---|---|
| A | Admitted starts by descent duration. Interval and onset counts are identical. A vertical offset of 0.12 separates their plotted lines. | [PDF](figures/fig_A.pdf) · [PNG](figures/fig_A.png) |
| B | Requests per trace for falls and trunk leans near the tilt threshold | [PDF](figures/fig_B.pdf) · [PNG](figures/fig_B.png) |
| C | Conditional snapshot scheduling loss for sitting, squatting and near-falls | [PDF](figures/fig_C.pdf) · [PNG](figures/fig_C.png) |

![Admitted starts across 40 descent durations](figures/fig_A.png)

![Mean requests at four noise levels for falls and trunk leans](figures/fig_B.png)

![Conditional scheduling loss with and without hysteresis](figures/fig_C.png)

## Optional inputs

Use `--ntu "path/to/skeletons"` with independently licensed NTU RGB+D skeleton files. Tilt estimates are approximate because the coordinates use the Kinect camera frame. The optional calibration file and Figure D are outside this release. Use `--abstract abstract_draft.txt` to count words in a local abstract.

## Related manuscript

Suryadiputra Liawatimena. *Real-Time Elderly Fall Detection Using Stereo Depth Camera With Spine-Aware Skeleton Graph Convolutional Network on Edge Hardware*. Research manuscript.

## License

[MIT License](LICENSE). Third-party datasets retain their own terms.
