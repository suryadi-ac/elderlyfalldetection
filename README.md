# Onset retention for skeleton-based fall detection

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25710089.svg)](https://doi.org/10.5281/zenodo.25710089)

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

## NTU RGB+D 120

[Official dataset and access request · ROSE Lab, Nanyang Technological University](https://rose1.ntu.edu.sg/dataset/actionRecognition/)

**The three CSV files and Figures A–C use synthetic motion.** They can be reproduced without an NTU account. The optional `--ntu` analysis lets researchers compare the simulation assumptions with movement in licensed skeleton recordings.

NTU RGB+D 120 extends the original 60-class collection to 120 action classes and 114,480 samples. It includes colour and infrared video, depth maps and 3D skeletons from Kinect v2 cameras. The skeleton format provides 25 joints per frame. The optional reader uses the Kinect coordinates directly, so tilt relative to the camera only approximates tilt relative to the floor.

### Access and permitted use

1. Apply through the [ROSE Lab portal](https://rose1.ntu.edu.sg/dataset/actionRecognition/). Register with an institutional email address, supply the requested supervisor details, submit the application and accept the dataset release agreement.
2. After approval, download the 3D skeleton data. To cover all four actions below, include the original collection and the extension. A080 is in the extension.
3. Keep the extracted files outside the repository. The dataset is for non-commercial academic research under ROSE Lab's terms. Redistribution or public release of derived datasets requires the lab's express permission. This repository's MIT license covers the code, not the NTU data.

### Optional local analysis

Place the selected `.skeleton` files directly in one directory. The reader does not scan subdirectories. It uses the following action codes from the [dataset authors' file naming guide](https://github.com/shahroudy/NTURGB-D).

| Filename code | Action | Label in the script |
|---|---|---|
| `A008` | Sitting down | `sit` |
| `A042` | Staggering | `stagger` |
| `A043` | Falling down | `fall` |
| `A080` | Squatting down | `squat` |

Run from the project root, replacing the last argument with your local directory. The first command copies the pooled simulation table so the script can skip the full stress test.

```bash
python -c "import shutil; shutil.copyfile('results/summary_pooled.csv', 'summary_pooled.csv')"
python onset_retention_full.py --figs-only --ntu "path/to/skeletons"
```

With usable input, the script writes `ntu_calibration.csv` and Figure D locally. It measures pelvic displacement and trunk tilt using the pelvis and spine-shoulder joints. The optional outputs are excluded from this release.

### Dataset citations

When publishing analyses of NTU recordings, follow the acknowledgement instructions in Section 7 of the [official dataset page](https://rose1.ntu.edu.sg/dataset/actionRecognition/) and cite both papers.

- A. Shahroudy, J. Liu, T.-T. Ng and G. Wang, [NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis](https://openaccess.thecvf.com/content_cvpr_2016/papers/Shahroudy_NTU_RGBD_A_CVPR_2016_paper.pdf), CVPR, 2016.
- J. Liu, A. Shahroudy, M. Perez, G. Wang, L.-Y. Duan and A. C. Kot, [NTU RGB+D 120: A Large-Scale Benchmark for 3D Human Activity Understanding](https://doi.org/10.1109/TPAMI.2019.2916873), IEEE Transactions on Pattern Analysis and Machine Intelligence, 42(10), 2684–2701, 2020.

## Cite the software

Suryadiputra Liawatimena (2026). *Onset-retention scheduling for skeleton-based fall detection on edge hardware* (v1.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25710089](https://doi.org/10.5281/zenodo.25710089)

[GitHub Release v1.0](https://github.com/suryadi-ac/elderlyfalldetection/releases/tag/v1.0) · [Zenodo archive](https://zenodo.org/records/25710089)

## Related manuscript

Suryadiputra Liawatimena. *Real-Time Elderly Fall Detection Using Stereo Depth Camera With Spine-Aware Skeleton Graph Convolutional Network on Edge Hardware*. Research manuscript.

## License

[MIT License](LICENSE). Third-party datasets retain their own terms.
