"""
onset_retention_full.py
One-file pipeline for the onset-retention manuscript.

  1. Deterministic regression tests (pulse and ramp; must match the paper)
  2. Multi-seed stress tests: classes fall, nearfall, sit, squat, lean
     - AR(1) pose noise, with / without hysteresis
     - rules: snapshot, interval, onset, periodic
  3. Pooled statistics: conditional scheduling loss with Wilson 95% CI,
     requests (mean +/- SD over seeds), requests per rising edge, delay
  4. Threshold sensitivity (gate-opening rate, all classes, clean signals)
  5. Figures (grayscale, print-safe): fig_A, fig_B, fig_C, fig_D (optional)
  6. Optional NTU RGB+D calibration (--ntu) and abstract word check (--abstract)

Usage:
  python onset_retention_full.py                 full run (5 seeds x 500 traces)
  python onset_retention_full.py --quick         fast smoke test
  python onset_retention_full.py --figs-only     redraw figures from CSV
  python onset_retention_full.py --ntu "D:\\skeletons"
  python onset_retention_full.py --abstract abstract_draft.txt

Outputs: stress_per_seed.csv, summary_pooled.csv, sensitivity_open_rate.csv,
         fig_A/B/C(/D) .pdf and 600-dpi .png, ntu_calibration.csv (optional)
Requires: numpy, pandas, matplotlib
Units: heights in mm, angles in degrees, time in frames (30 fps).
"""
import argparse, glob, os, re, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FPS, S, LAG = 30, 10, 15
TAU_MM, THETA_DEG = 300.0, 45.0
EPS = 1e-6
RULES = ["snapshot", "interval", "onset", "periodic"]
N, PRE = 240, 30              # trace length (multiple of S), constant prehistory
LEVELS = [(0, 0), (5, 1), (10, 2), (20, 3)]   # (sigma_h mm, sigma_theta deg)
HYST = [(0, 0), (50, 5)]                       # (mm, deg): off / on
RHO = 0.5


# ================================================================ gate
def gate(h_mm, theta_deg, tau=TAU_MM, th=THETA_DEG, hyst_mm=0.0, hyst_deg=0.0):
    """Strict-inequality gate. Opens when theta > th OR drop15 > tau.
    With hysteresis it stays open while theta > th-hyst_deg OR drop > tau-hyst_mm.
    hyst = 0 gives the memoryless rule of Eq. (1)."""
    n = len(h_mm)
    hp = np.concatenate([np.full(LAG, h_mm[0]), h_mm[:-LAG]])   # constant prehistory
    d = hp - h_mm
    g = np.zeros(n, dtype=int)
    on = False
    for t in range(n):
        if on:
            on = (theta_deg[t] > th - hyst_deg + EPS) or (d[t] > tau - hyst_mm + EPS)
        else:
            on = (theta_deg[t] > th + EPS) or (d[t] > tau + EPS)
        g[t] = int(on)
    return g


def rising_edges(g):
    return int(g[0]) + int(np.sum((g[1:] == 1) & (g[:-1] == 0)))


# ====================================================== schedulers
def schedule(g, rule, stride=S):
    """Frames at which a classifier request is issued."""
    req, flag, prev, any_pos = [], False, 0, False
    for t in range(len(g)):
        if g[t] == 1 and prev == 0:
            flag = True
        if g[t] == 1:
            any_pos = True
        if (t + 1) % stride == 0:
            if rule == "snapshot" and g[t] == 1:
                req.append(t)
            elif rule == "interval" and any_pos:
                req.append(t)
            elif rule == "onset" and flag:
                req.append(t)
            elif rule == "periodic":
                req.append(t)
            if rule == "onset":
                flag = False
            any_pos = False
        prev = g[t]
    return req


# ============================================ regression tests
def pulse_test():
    out = {r: [0, 0] for r in ("snapshot", "interval", "onset")}
    for s in range(S):
        for L in range(1, 11):
            g = np.zeros(20, dtype=int)
            g[s:s + L] = 1
            for r in out:
                req = schedule(g, r)
                out[r][0] += int(len(req) > 0)
                out[r][1] += len(req)
    return out


def ramp_test():
    out = {r: [0, 0] for r in ("snapshot", "interval", "onset")}
    eligible = 0
    for D in range(1, 41):
        for s in range(S):
            t = np.arange(80)
            t0 = 10 + s
            h = 1000.0 - 400.0 * np.clip((t - t0) / D, 0, 1)
            g = gate(h, np.zeros(80))
            eligible += int(g.any())
            for r in out:
                req = schedule(g, r)
                out[r][0] += int(g.any() and len(req) > 0)
                out[r][1] += len(req)
    return eligible, out


def regression():
    p = pulse_test()
    e, rp = ramp_test()
    exp_p = {"snapshot": [55, 55], "interval": [100, 145], "onset": [100, 100]}
    exp_r = {"snapshot": [165, 186], "interval": [190, 357], "onset": [190, 190]}
    ok = (p == exp_p) and (rp == exp_r) and (e == 190)
    print("=== Deterministic regression ===")
    print(" pulse:", p, "expected", exp_p)
    print(" ramp :", rp, "eligible", e, "expected", exp_r, "/ 190")
    print(" RESULT:", "PASS" if ok else "FAIL  (stop and check before using any number)")
    return ok


# ================================================ trajectories
def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return 3 * u**2 - 2 * u**3


def _base(rng):
    return rng.uniform(880, 1000), rng.uniform(2, 8)    # h0 mm, th0 deg


def make_fall(rng, s):
    t = np.arange(N); t0 = PRE + s
    h0, th0 = _base(rng)
    D = rng.integers(8, 31)
    drop = rng.uniform(450, 750)
    p = rng.uniform(1.5, 3.0)
    u = np.clip((t - t0) / D, 0, 1)
    h = np.maximum(h0 - drop * u**p, 100.0)
    th = th0 + (rng.uniform(40, 90) - th0) * smooth(u)
    return h, th


def make_nearfall(rng, s):
    """NEW. Stumble: fast descent, (almost) no hold, quick recovery.
    The gate may stay open for fewer than S frames."""
    t = np.arange(N); t0 = PRE + s
    h0, th0 = _base(rng)
    D = rng.integers(8, 21)           # descent 0.27-0.7 s
    H = rng.integers(0, 9)            # hold at the bottom, 0-0.3 s
    R = rng.integers(10, 26)          # recovery 0.33-0.83 s
    drop = rng.uniform(400, 700)
    peak = rng.uniform(50, 80)
    u = smooth((t - t0) / D) - smooth((t - (t0 + D + H)) / R)
    return h0 - drop * u, th0 + (peak - th0) * u


def make_sit(rng, s):
    t = np.arange(N); t0 = PRE + s
    h0, th0 = _base(rng)
    D = rng.integers(15, 46)
    drop = rng.uniform(300, 500)
    u = np.clip((t - t0) / D, 0, 1)
    return h0 - drop * smooth(u), th0 + rng.uniform(5, 30) * np.sin(np.pi * u)


def make_squat(rng, s):
    t = np.arange(N); t0 = PRE + s
    h0, th0 = _base(rng)
    D = rng.integers(20, 61); H = rng.integers(15, 46)
    drop = rng.uniform(350, 600)
    u = smooth((t - t0) / D) - smooth((t - (t0 + D + H)) / D)
    return h0 - drop * u, th0 + rng.uniform(10, 35) * u


def make_lean(rng, s):
    """Trunk tilt held near the 45-degree threshold."""
    t = np.arange(N); t0 = PRE + s
    h0, th0 = _base(rng)
    hold = rng.integers(40, 101)
    m = rng.choice([44.0, 45.0, 46.0])
    u = smooth((t - t0) / 10) - smooth((t - (t0 + 10 + hold)) / 10)
    return np.full(N, h0), th0 + (m - th0) * u


MAKERS = {"fall": make_fall, "nearfall": make_nearfall, "sit": make_sit,
          "squat": make_squat, "lean": make_lean}


def ar1(rng, n, sigma, rho):
    if sigma == 0:
        return np.zeros(n)
    w = rng.normal(0, 1, n)
    e = np.zeros(n)
    e[0] = sigma * w[0]
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * sigma * w[i]
    return e


# ================================================ experiment
def run(n, sigma_h, sigma_th, hyst_mm, hyst_deg, seed, rho=RHO):
    """Trajectories come from rng_t and noise from rng_n, so trajectories are
    identical across noise / hysteresis conditions (paired design)."""
    rng_t = np.random.default_rng(seed)
    rng_n = np.random.default_rng(seed + 10_000)
    rows = []
    for cls, maker in MAKERS.items():
        for i in range(n):
            s = i % S
            h, theta = maker(rng_t, s)
            h = h + ar1(rng_n, N, sigma_h, rho)
            theta = theta + ar1(rng_n, N, sigma_th, rho)
            g = gate(h, theta, TAU_MM, THETA_DEG, hyst_mm, hyst_deg)
            opened = bool(g.any())
            first = int(np.argmax(g)) if opened else -1
            edges = rising_edges(g)
            for rule in RULES:
                req = schedule(g, rule)
                after = [r for r in req if r >= first] if opened else []
                rows.append((cls, rule, sigma_h, hyst_mm, int(opened),
                             int(opened and not after), len(req), edges,
                             (after[0] - first) if after else np.nan))
    cols = ["cls", "rule", "sigma_h", "hyst_mm", "opened", "lost",
            "requests", "edges", "delay"]
    return pd.DataFrame(rows, columns=cols)


def per_seed(df, seed):
    keys = ["cls", "rule", "sigma_h", "hyst_mm"]
    g = df.groupby(keys).agg(n=("opened", "size"), n_open=("opened", "sum"),
                             n_lost=("lost", "sum"), requests=("requests", "mean"),
                             edges=("edges", "mean"), delay=("delay", "mean"))
    g = g.reset_index()
    g.insert(0, "seed", seed)
    return g


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, c - h), min(1.0, c + h)


def pooled(ps):
    keys = ["cls", "rule", "sigma_h", "hyst_mm"]
    rows = []
    for k, g in ps.groupby(keys):
        n, no, nl = int(g.n.sum()), int(g.n_open.sum()), int(g.n_lost.sum())
        lo, hi = wilson(nl, no)
        e_sum = g.edges.sum()
        rows.append(dict(zip(keys, k),
                         n=n, n_open=no, open_rate=no / n,
                         cond_loss=nl / no if no else np.nan, ci_lo=lo, ci_hi=hi,
                         req_mean=g.requests.mean(),
                         req_sd=g.requests.std(ddof=1) if len(g) > 1 else np.nan,
                         edges=g.edges.mean(),
                         req_per_edge=g.requests.sum() / e_sum if e_sum > 0 else np.nan,
                         delay=g.delay.mean()))
    return pd.DataFrame(rows)


def stress(n, seeds):
    parts, total, k, t0 = [], len(seeds) * len(LEVELS) * len(HYST), 0, time.time()
    for sd in seeds:
        for sh, st in LEVELS:
            for hm, hd in HYST:
                k += 1
                d = run(n, sh, st, hm, hd, sd)
                parts.append(per_seed(d, sd))
                el = time.time() - t0
                print(f"  [{k}/{total}] seed={sd} sigma_h={sh} hyst={hm}  "
                      f"elapsed {el:.0f}s, ETA {el / k * (total - k):.0f}s")
    ps = pd.concat(parts, ignore_index=True)
    ps.to_csv("stress_per_seed.csv", index=False)
    pool = pooled(ps)
    pool.to_csv("summary_pooled.csv", index=False)
    return pool


def sensitivity(n=200, seed=1):
    rows = []
    for cls, maker in MAKERS.items():
        for tau in (200, 300, 400):
            for th in (30, 45, 60):
                rng = np.random.default_rng(seed)
                k = 0
                for i in range(n):
                    h, theta = maker(rng, i % S)
                    k += int(gate(h, theta, tau, th).any())
                rows.append(dict(cls=cls, tau=tau, theta=th, open_rate=k / n))
    df = pd.DataFrame(rows)
    df.to_csv("sensitivity_open_rate.csv", index=False)
    for cls in MAKERS:
        print(f"\n gate-opening rate, class = {cls}  (rows tau mm, cols theta deg)")
        print(df[df.cls == cls].pivot(index="tau", columns="theta",
                                      values="open_rate").round(3).to_string())
    return df


# ================================================== figures
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": "black",
    "axes.linewidth": 0.8, "lines.linewidth": 1.2, "figure.dpi": 150,
})
W = 3.4        # single column (in); two-panel figures use 6.5

STYLE = {
    "snapshot": dict(linestyle=":", marker="v", color="0.45", markerfacecolor="white"),
    "interval": dict(linestyle="--", marker="s", color="0.25", markerfacecolor="white"),
    "onset": dict(linestyle="-", marker="o", color="black", markerfacecolor="black"),
}
STYLE_H = {
    "onset": dict(linestyle=(0, (5, 1, 1, 1)), marker="D", color="0.35",
                  markerfacecolor="0.35"),
    "interval": dict(linestyle=(0, (3, 1, 1, 1, 1, 1)), marker="^", color="0.6",
                     markerfacecolor="white"),
}
LABEL = {"snapshot": "Snapshot", "interval": "Interval", "onset": "Onset"}


def save(fig, name):
    fig.savefig(f"{name}.pdf")
    fig.savefig(f"{name}.png", dpi=600)
    plt.close(fig)
    print("saved", name)


def fig_a():
    Ds = np.arange(1, 41)
    adm = {r: [] for r in ("snapshot", "interval", "onset")}
    elig = []
    for D in Ds:
        cnt = {r: 0 for r in adm}
        e = 0
        for s in range(S):
            t = np.arange(80); t0 = 10 + s
            h = 1000.0 - 400.0 * np.clip((t - t0) / D, 0, 1)
            g = gate(h, np.zeros(80))
            e += int(g.any())
            for r in adm:
                cnt[r] += int(g.any() and len(schedule(g, r)) > 0)
        for r in adm:
            adm[r].append(cnt[r])
        elig.append(e)
    fig, ax = plt.subplots(figsize=(W, 2.5))
    ax.fill_between(Ds, 0, elig, step="mid", color="0.88", label="Gate opens")
    for r in ("snapshot", "interval", "onset"):
        y = np.array(adm[r]) + (0.12 if r == "interval" else 0)
        ax.plot(Ds, y, label=LABEL[r], markersize=3.5, markevery=2, **STYLE[r])
    ax.axvline(19.5, color="black", lw=0.8)
    ax.text(21.0, 2.0, "D = 20: threshold\nloss begins", fontsize=8, va="bottom")
    ax.set_xlabel("Descent duration D (frame intervals)")
    ax.set_ylabel("Admitted starts (of 10)")
    ax.set_ylim(-0.3, 10.8)
    ax.legend(loc="upper right", fontsize=7, frameon=True, edgecolor="black", fancybox=False)
    fig.tight_layout()
    save(fig, "fig_A")


def fig_b(pool):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharex=True)
    series = [("snapshot", 0, "Snapshot"), ("interval", 0, "Interval"),
              ("interval", 50, "Interval + hysteresis"), ("onset", 0, "Onset"),
              ("onset", 50, "Onset + hysteresis")]
    for ax, cls, ttl in zip(axes, ["fall", "lean"], ["(a) Fall", "(b) Trunk lean near 45°"]):
        for r, hy, lab in series:
            d = pool[(pool.cls == cls) & (pool.rule == r) &
                     (pool.hyst_mm == hy)].sort_values("sigma_h")
            if d.empty:
                continue
            st = STYLE_H[r] if hy > 0 else STYLE[r]
            ax.errorbar(d.sigma_h, d.req_mean, yerr=d.req_sd.fillna(0), label=lab,
                        capsize=2, markersize=4, **st)
        ax.set_yscale("log")
        ax.set_xlabel(r"Height noise $\sigma_h$ (mm)")
        ax.set_title(ttl, fontsize=9)
        ax.set_xticks([0, 5, 10, 20])
    axes[0].set_ylabel("Requests per trace (mean ± SD)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    save(fig, "fig_B")


def fig_c(pool):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.7), sharey=True)
    sty = [(0, "Without hysteresis", dict(marker="s", color="black", markerfacecolor="white"), -0.5),
           (50, "With hysteresis", dict(marker="D", color="0.4", markerfacecolor="0.4"), 0.5)]
    for ax, cls, ttl in zip(axes, ["sit", "squat", "nearfall"],
                            ["(a) Sit-down", "(b) Squat", "(c) Near-fall"]):
        for hy, lab, st, off in sty:
            d = pool[(pool.cls == cls) & (pool.rule == "snapshot") &
                     (pool.hyst_mm == hy)].sort_values("sigma_h")
            if d.empty:
                continue
            p = d.cond_loss.values * 100
            err = [p - d.ci_lo.values * 100, d.ci_hi.values * 100 - p]
            ax.errorbar(d.sigma_h.values + off, p, yerr=err, capsize=2, markersize=4,
                        linestyle="-", label=lab, **st)
        ax.set_xlabel(r"Height noise $\sigma_h$ (mm)")
        ax.set_title(ttl, fontsize=9)
        ax.set_xticks([0, 5, 10, 20])
    axes[0].set_ylabel("Snapshot scheduling loss (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig_C")


def fig_d(path="ntu_calibration.csv"):
    if not os.path.exists(path):
        print("skip Fig D:", path, "not found")
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(W, 2.5))
    bins = np.arange(0, 91, 5)
    sty = {"fall": ("-", "black"), "stagger": ("--", "0.3"),
           "sit": ("-.", "0.5"), "squat": (":", "0.2")}
    for c, (ls, col) in sty.items():
        d = df[df.cls == c].dur_10_90.dropna()
        if len(d):
            ax.hist(d, bins=bins, histtype="step", linestyle=ls, color=col,
                    label=f"{c} (n={len(d)})")
    ax.set_xlabel("Descent duration, 10-90% of drop (frames)")
    ax.set_ylabel("Clips")
    ax.legend(frameon=True, edgecolor="black", fancybox=False)
    fig.tight_layout()
    save(fig, "fig_D")


# ================================================ NTU (optional)
NTU_CLASSES = {43: "fall", 42: "stagger", 8: "sit", 80: "squat"}


def read_skeleton(path):
    with open(path) as f:
        tok = f.read().splitlines()
    i = 0
    nfr = int(tok[i]); i += 1
    bodies = {}
    for fr in range(nfr):
        nb = int(tok[i]); i += 1
        for _ in range(nb):
            bid = tok[i].split()[0]; i += 1
            nj = int(tok[i]); i += 1
            j = np.zeros((nj, 3))
            for k in range(nj):
                v = tok[i].split(); i += 1
                j[k] = [float(v[0]), float(v[1]), float(v[2])]
            bodies.setdefault(bid, []).append((fr, j))
    if not bodies:
        return None
    bid = max(bodies, key=lambda b: len(bodies[b]))
    data = bodies[bid]
    frames = np.array([d[0] for d in data])
    if np.any(np.diff(frames) != 1):
        return None
    return np.stack([d[1] for d in data])


def ntu_features(sk):
    pelvis, chest = sk[:, 0, :], sk[:, 20, :]
    h = pelvis[:, 1] * 1000.0
    v = chest - pelvis
    theta = np.degrees(np.arccos(np.clip(v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-9), -1, 1)))
    if len(h) <= LAG:
        return None
    drop15 = h[:-LAG] - h[LAG:]
    peak = int(np.argmax(drop15))
    base = h[:LAG].mean()
    total = base - h.min()
    dur = np.nan
    if total > 50:
        i10 = np.argmax(h < base - 0.1 * total)
        i90 = np.argmax(h < base - 0.9 * total)
        dur = max(i90 - i10, 1)
    return dict(frames=len(h), total_drop_mm=total, dur_10_90=dur,
                max_drop15_mm=float(drop15.max()), max_tilt_deg=float(theta.max()),
                tilt_at_peak=float(theta[min(peak + LAG, len(theta) - 1)]),
                tilt_start=float(np.median(theta[:LAG])))


def ntu_main(root):
    rows = []
    for p in glob.glob(os.path.join(root, "*.skeleton")):
        m = re.search(r"A(\d{3})", os.path.basename(p))
        if not m or int(m.group(1)) not in NTU_CLASSES:
            continue
        sk = read_skeleton(p)
        if sk is None or sk.shape[1] < 21:
            continue
        ft = ntu_features(sk)
        if ft:
            ft.update(file=os.path.basename(p), cls=NTU_CLASSES[int(m.group(1))])
            rows.append(ft)
    if not rows:
        print("NTU: no usable files found in", root)
        return
    df = pd.DataFrame(rows)
    df.to_csv("ntu_calibration.csv", index=False)
    cols = ["total_drop_mm", "dur_10_90", "max_drop15_mm", "max_tilt_deg"]
    pd.set_option("display.width", 200)
    print(df.groupby("cls")[cols].describe(percentiles=[.05, .5, .95]).T.round(1).to_string())
    gate_frac = ((df.max_drop15_mm > 300) | (df.max_tilt_deg > 45)).groupby(df.cls).mean()
    print("\nFraction of clips that would open the gate:")
    print(gate_frac.round(3))
    print("Caveat: Kinect camera frame, not floor-aligned; tilt is approximate.")


# ================================================ reporting
def check_abstract(path):
    txt = open(path, encoding="utf-8").read()
    n = len(re.findall(r"\S+", txt))
    print(f"Abstract: {n} words ->", "OK (100-200)" if 100 <= n <= 200 else "OUT OF RANGE")
    if "[" in txt and "]" in txt:
        print("Warning: the text still contains [placeholders].")


def key_numbers(pool):
    def g(cls, rule, sh, hy, col):
        r = pool[(pool.cls == cls) & (pool.rule == rule) &
                 (pool.sigma_h == sh) & (pool.hyst_mm == hy)]
        return float(r[col].iloc[0]) if len(r) else np.nan
    print("\n================ KEY NUMBERS FOR THE MANUSCRIPT ================")
    print("\n[Snapshot conditional scheduling loss, % (95% Wilson CI), n_open]")
    for cls in ("sit", "squat", "nearfall", "fall", "lean"):
        for hy in (0, 50):
            for sh in (0, 20):
                print(f"  {cls:9s} hyst={hy:2d} sigma_h={sh:2d}: "
                      f"{100 * g(cls, 'snapshot', sh, hy, 'cond_loss'):5.1f} "
                      f"({100 * g(cls, 'snapshot', sh, hy, 'ci_lo'):.1f}-"
                      f"{100 * g(cls, 'snapshot', sh, hy, 'ci_hi'):.1f}) "
                      f"n_open={int(g(cls, 'snapshot', sh, hy, 'n_open'))}")
    worst = pool[pool.rule.isin(["onset", "interval"])].cond_loss.max()
    print(f"\n[Max conditional loss of onset/interval over all cells]: {worst:.4f}  (expect 0)")
    print("\n[Requests per trace, mean +/- SD]")
    for cls in ("fall", "nearfall", "lean"):
        for rule, hy in [("snapshot", 0), ("interval", 0), ("interval", 50),
                         ("onset", 0), ("onset", 50)]:
            vals = "  ".join(f"{g(cls, rule, sh, hy, 'req_mean'):6.2f}"
                             f"+/-{g(cls, rule, sh, hy, 'req_sd'):.2f}" for sh in (0, 5, 10, 20))
            print(f"  {cls:9s} {rule:8s} hyst={hy:2d}: {vals}   (sigma_h 0,5,10,20)")
    on = pool[(pool.rule == "onset") & pool.req_per_edge.notna()].req_per_edge
    print(f"\n[Onset requests per rising edge] min {on.min():.3f}, max {on.max():.3f}  (claim: <= 1)")
    iv = pool[(pool.rule == "interval") & pool.req_per_edge.notna()].req_per_edge
    print(f"[Interval requests per rising edge] min {iv.min():.3f}, max {iv.max():.3f}  (NOT bounded by 1)")
    print(f"[Periodic requests per trace] {N // S}")
    print("[Edges per trace, onset rows]")
    for cls in ("fall", "lean"):
        for hy in (0, 50):
            vals = "  ".join(f"{g(cls, 'onset', sh, hy, 'edges'):5.2f}" for sh in (0, 5, 10, 20))
            print(f"  {cls:9s} hyst={hy:2d}: {vals}")
    print("\n[Mean scheduling delay, frames, onset] "
          "(theory bound S-1 = 9; this is scheduling delay, not detection latency)")
    for cls in MAKERS:
        print(f"  {cls:9s}: {g(cls, 'onset', 0, 0, 'delay'):.2f} (sigma_h=0), "
              f"{g(cls, 'onset', 20, 0, 'delay'):.2f} (sigma_h=20)")
    print("================================================================")


# ================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="n=100, 2 seeds")
    ap.add_argument("--n", type=int, default=500, help="traces per class and condition")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ntu", help="folder with NTU .skeleton files")
    ap.add_argument("--abstract", help="abstract text file to word-count")
    ap.add_argument("--figs-only", action="store_true")
    a = ap.parse_args()

    if a.abstract:
        check_abstract(a.abstract)

    if a.figs_only:
        if not os.path.exists("summary_pooled.csv"):
            sys.exit("summary_pooled.csv not found; run without --figs-only first.")
        pool = pd.read_csv("summary_pooled.csv")
    else:
        if not regression():
            print("Regression FAILED. Continuing, but do not trust any number.")
        n, nseeds = (100, 2) if a.quick else (a.n, a.seeds)
        print(f"\n=== Stress tests: n={n} per class, seeds={nseeds}, "
              f"classes={list(MAKERS)} ===")
        pool = stress(n, list(range(nseeds)))
        print("\n=== Threshold sensitivity ===")
        sensitivity(n=100 if a.quick else 200)

    if a.ntu:
        print("\n=== NTU calibration ===")
        ntu_main(a.ntu)

    print("\n=== Figures ===")
    fig_a()
    fig_b(pool)
    fig_c(pool)
    fig_d()
    key_numbers(pool)


if __name__ == "__main__":
    main()