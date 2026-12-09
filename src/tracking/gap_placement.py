"""Experiment: does the position of a missing-data gap matter more than its size."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from tracking.ekf import make_truth, run_ekf_augmented
from tracking.kalman_filter import (
    BZ,
    DT,
    MASS,
    N_STEPS,
    OMEGA,
    Q_CHARGE,
    SIGMA,
    SPEED,
    run_kalman_filter,
)
from tracking.kalman_filter import (
    SIGMA_A as KF_SIGMA_A,
)
from tracking.lstm_model import (
    OMEGA_PRIOR,
    OMEGA_PRIOR_VAR,
    TrackLSTM,
    make_dataset,
    make_gap_mask,
    normalisation_stats,
    paired_stats,
    predict,
    seq_error,
    train_model,
)
from tracking.simulate_trajectory import add_measurement_noise, generate_true_trajectory

matplotlib.use("Agg")


SEED = 0
GAP_LEN = 100

GAP_STARTS = {"early": 60, "middle": 240, "late": 420}

SCORE_FROM = N_STEPS - 100

OVERLAP_START = 500

TRAIN_RATES_EXTENDED = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8]


def contiguous_mask(n_steps, start, length):
    """Boolean mask with one contiguous run of missing hits."""
    valid = np.ones(n_steps, dtype=bool)
    valid[start:start + length] = False
    valid[:2] = True
    return valid


def mixed_training_masks(n_traj, n_steps, rng):
    """Training masks: half uniform random deletion, half contiguous gaps."""
    V = np.ones((n_traj, n_steps), dtype=bool)
    for i in range(n_traj):
        if rng.random() < 0.5:
            rate = TRAIN_RATES_EXTENDED[int(
                rng.integers(len(TRAIN_RATES_EXTENDED)))]
            V[i] = make_gap_mask((n_steps,), rate, rng)
        else:
            length = int(rng.integers(20, 200))
            start = int(rng.integers(2, max(3, n_steps - length)))
            V[i] = contiguous_mask(n_steps, start, length)
    return V


def score_window(pred_x, pred_y, true_x, true_y):
    """Mean error over the fixed window at the end of the track."""
    dx = pred_x[SCORE_FROM:] - true_x[SCORE_FROM:]
    dy = pred_y[SCORE_FROM:] - true_y[SCORE_FROM:]
    return float(np.mean(np.hypot(dx, dy)))


if __name__ == "__main__":
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    px, py, _, _ = make_truth()
    n_pts = len(px)

    print("GAP PLACEMENT: does WHEN matter more than HOW MANY?")
    print(
        f"  gap length {GAP_LEN} steps ({100*GAP_LEN/n_pts:.0f}% of the track)")
    print(f"  scored over steps {SCORE_FROM}-{n_pts}, identical for every "
          f"condition")
    print("  three clean conditions are disjoint from the scoring window; "
          "'overlapping' is not, and is reported separately")

    N_TRAIN = 1200
    print(f"\n  retraining LSTM on {N_TRAIN} tracks, uniform rates to 80% "
          f"AND contiguous bursts...")
    Xtr, Ytr, _ = make_dataset(N_TRAIN, N_STEPS, SIGMA, rng)
    Vtr = torch.from_numpy(mixed_training_masks(N_TRAIN, n_pts, rng))
    mu, sd = normalisation_stats(Xtr, Vtr)

    model = TrackLSTM()
    t_train = train_model(model, Xtr, Ytr, Vtr, mu, sd, epochs=40)
    print(f"  trained in {t_train:.1f}s "
          f"({100*(1-Vtr.float().mean()):.1f}% of hits deleted overall)")

    N_EVAL = 100
    conditions = [("no gap", None)] + list(GAP_STARTS.items())
    conditions.append(("overlapping", OVERLAP_START))

    print(f"\n  {N_EVAL} trials per condition, identical noise and identical "
          f"masks across methods")
    print(f"\n  {'condition':>10} {'gap steps':>12} {'KF-CV':>9} {'EKF':>9} "
          f"{'LSTM':>9} {'EKF omega':>10}")

    results = {}
    for name, start in conditions:
        kf_e, ekf_e, w_final, meas, masks = [], [], [], [], []

        for s in range(N_EVAL):
            mx, my = add_measurement_noise(px, py, SIGMA, seed=700000 + s)
            valid = (np.ones(n_pts, dtype=bool) if start is None
                     else contiguous_mask(n_pts, start, GAP_LEN))

            a1, b1, _ = run_kalman_filter(mx, my, DT, SIGMA, KF_SIGMA_A,
                                          omega=OMEGA, speed=SPEED, valid=valid)
            a2, b2, we, _, _ = run_ekf_augmented(
                mx, my, DT, SIGMA, 0.0, 0.0,
                OMEGA_PRIOR, OMEGA_PRIOR_VAR, valid=valid)

            kf_e.append(score_window(a1, b1, px, py))
            ekf_e.append(score_window(a2, b2, px, py))
            w_final.append(we[-1])
            meas.append(np.stack([mx, my], -1))
            masks.append(valid)

        Xev = torch.from_numpy(np.stack(meas).astype(np.float32))
        Vev = torch.from_numpy(np.stack(masks))
        Yev = torch.from_numpy(
            np.tile(np.stack([px, py], -1).astype(np.float32), (N_EVAL, 1, 1)))
        p_ev, _ = predict(model, Xev, Vev, mu, sd)
        lstm_e = seq_error(p_ev, Yev, burn_in=SCORE_FROM)

        kf_e, ekf_e, w_final = map(np.array, (kf_e, ekf_e, w_final))
        results[name] = dict(kf=kf_e, ekf=ekf_e, lstm=lstm_e, omega=w_final)

        span = "-" if start is None else f"{start}-{start+GAP_LEN}"
        print(f"  {name:>10} {span:>12} {kf_e.mean():9.5f} {ekf_e.mean():9.5f} "
              f"{lstm_e.mean():9.5f} {w_final.mean():10.5f}")

    base = results["no gap"]
    print("\n  degradation relative to no gap (RECOVERY only, gaps disjoint "
          "from the scoring window):")
    print(f"  {'condition':>10} {'KF-CV':>9} {'EKF':>9} {'LSTM':>9}")
    for name, _ in conditions[1:-1]:
        r = results[name]
        print(f"  {name:>10} {r['kf'].mean()/base['kf'].mean():8.2f}x "
              f"{r['ekf'].mean()/base['ekf'].mean():8.2f}x "
              f"{r['lstm'].mean()/base['lstm'].mean():8.2f}x")

    r = results["overlapping"]
    print(f"\n  OVERLAPPING gap {OVERLAP_START}-{OVERLAP_START+GAP_LEN} vs "
          f"scoring window {SCORE_FROM}-{n_pts}")
    _blind = max(0, min(OVERLAP_START + GAP_LEN, n_pts) -
                 max(OVERLAP_START, SCORE_FROM))
    _scored = n_pts - SCORE_FROM
    print(f"  {_blind} of {_scored} scored steps are blind, "
          f"{_scored - _blind} are post-recovery.")
    print("  NOT comparable in kind to the three conditions above: this is "
          "dominated by")
    print("  blindness during measurement, not by damage from an earlier gap.")
    print(f"  {'':>10} {'KF-CV':>9} {'EKF':>9} {'LSTM':>9}")
    print(f"  {'absolute':>10} {r['kf'].mean():9.5f} {r['ekf'].mean():9.5f} "
          f"{r['lstm'].mean():9.5f}")
    print(f"  {'vs no gap':>10} {r['kf'].mean()/base['kf'].mean():8.2f}x "
          f"{r['ekf'].mean()/base['ekf'].mean():8.2f}x "
          f"{r['lstm'].mean()/base['lstm'].mean():8.2f}x")

    print("\n  for comparison, Phase 2 rate effect (0% -> 40% uniform):")
    print("    KF-CV 1.25x   EKF 1.29x   LSTM 1.44x")

    early, late = results["early"], results["late"]
    print("\n  early vs late gap, same number of hits removed:")
    for key, label in [("kf", "KF-CV"), ("ekf", "EKF"), ("lstm", "LSTM")]:
        ratio = early[key].mean() / late[key].mean()
        _, _, t = paired_stats(early[key], late[key])
        verdict = ("significant" if abs(t) > 3
                   else "marginal" if abs(t) > 2 else "NOT significant")
        print(f"    {label:6s} {ratio:6.2f}x   t = {t:+7.2f}   {verdict}")

    print(f"\n  U-shape check (paired, {N_EVAL} trials):")
    for key, label in [("kf", "KF-CV"), ("ekf", "EKF"), ("lstm", "LSTM")]:
        vals = {n: results[n][key].mean() / base[key].mean()
                for n in ("early", "middle", "late")}
        _, _, t_e = paired_stats(results["early"][key], results["middle"][key])
        _, _, t_l = paired_stats(results["late"][key], results["middle"][key])
        if t_e > 3 and t_l > 3:
            shape = "U-shaped (middle cheapest, both sides significant)"
        elif t_e > 3:
            shape = "early penalty only"
        elif t_l > 3:
            shape = "late penalty only"
        else:
            shape = "FLAT (no significant dependence on gap position)"
        print(f"    {label:6s} early {vals['early']:5.2f}x  "
              f"middle {vals['middle']:5.2f}x  late {vals['late']:5.2f}x")
        print(f"    {'':6s}   t(early-mid) {t_e:+6.2f}  t(late-mid) {t_l:+6.2f}"
              f"   -> {shape}")

    print(f"\n  EKF omega recovery (true = {OMEGA}):")
    for name, _ in conditions:
        w = results[name]["omega"]
        print(f"    {name:>10} {w.mean():.5f}  (error "
              f"{abs(w.mean()-OMEGA):.5f})")

    ox_v, oy_v, _, _ = generate_true_trajectory(
        Q_CHARGE, MASS, BZ, 0.4, -0.4, 1.0, 0.0, DT, N_STEPS)

    print("\n  OFF-CENTRE VERIFICATION (start 0.4, -0.4), degradation vs no gap")
    print(f"  {'condition':>10} {'KF-CV':>9} {'EKF':>9} {'LSTM':>9}")

    off = {}
    for name, start in conditions:
        kf_e, ekf_e, meas, masks = [], [], [], []
        for s_ in range(N_EVAL):
            mx, my = add_measurement_noise(ox_v, oy_v, SIGMA, seed=750000 + s_)
            valid = (np.ones(n_pts, dtype=bool) if start is None
                     else contiguous_mask(n_pts, start, GAP_LEN))
            a1, b1, _ = run_kalman_filter(mx, my, DT, SIGMA, KF_SIGMA_A,
                                          omega=OMEGA, speed=SPEED, valid=valid)
            a2, b2, _, _, _ = run_ekf_augmented(
                mx, my, DT, SIGMA, 0.0, 0.0,
                OMEGA_PRIOR, OMEGA_PRIOR_VAR, valid=valid)
            kf_e.append(score_window(a1, b1, ox_v, oy_v))
            ekf_e.append(score_window(a2, b2, ox_v, oy_v))
            meas.append(np.stack([mx, my], -1))
            masks.append(valid)

        Xo = torch.from_numpy(np.stack(meas).astype(np.float32))
        Vo = torch.from_numpy(np.stack(masks))
        Yo = torch.from_numpy(np.tile(
            np.stack([ox_v, oy_v], -1).astype(np.float32), (N_EVAL, 1, 1)))
        p_o, _ = predict(model, Xo, Vo, mu, sd)
        off[name] = dict(kf=np.array(kf_e), ekf=np.array(ekf_e),
                         lstm=seq_error(p_o, Yo, burn_in=SCORE_FROM))

    ob = off["no gap"]
    for name, _ in conditions[1:-1]:
        r = off[name]
        print(f"  {name:>10} {r['kf'].mean()/ob['kf'].mean():8.2f}x "
              f"{r['ekf'].mean()/ob['ekf'].mean():8.2f}x "
              f"{r['lstm'].mean()/ob['lstm'].mean():8.2f}x")

    _, _, t_off = paired_stats(off["early"]["lstm"], off["middle"]["lstm"])
    print(f"  LSTM early-vs-middle, off-centre: t = {t_off:+.2f}   "
          f"{'still immune' if abs(t_off) < 3 else 'VULNERABLE off-centre'}")

    N_WARM = 200
    steady_lo, steady_hi = 300, 400

    def warmup_length(curve, tol=1.2):
        """First step after which the error stays within tol of its steady state."""
        steady = curve[steady_lo:steady_hi].mean()
        for k in range(steady_lo):
            if np.all(curve[k:steady_lo] < tol * steady):
                return k, steady
        return None, steady

    def warmup_curves(tx, ty, seed0):
        """Mean per-step error of each method on a given true track."""
        kf_c = np.zeros(len(tx))
        ekf_c = np.zeros(len(tx))
        ms = []
        for j in range(N_WARM):
            mx, my = add_measurement_noise(tx, ty, SIGMA, seed=seed0 + j)
            a1, b1, _ = run_kalman_filter(mx, my, DT, SIGMA, KF_SIGMA_A,
                                          omega=OMEGA, speed=SPEED)
            a2, b2, _, _, _ = run_ekf_augmented(mx, my, DT, SIGMA, 0.0, 0.0,
                                                OMEGA_PRIOR, OMEGA_PRIOR_VAR)
            kf_c += np.hypot(a1 - tx, b1 - ty)
            ekf_c += np.hypot(a2 - tx, b2 - ty)
            ms.append(np.stack([mx, my], -1))
        kf_c /= N_WARM
        ekf_c /= N_WARM

        Xw = torch.from_numpy(np.stack(ms).astype(np.float32))
        Vw = torch.ones(N_WARM, len(tx), dtype=torch.bool)
        Yw = torch.from_numpy(
            np.tile(np.stack([tx, ty], -1).astype(np.float32), (N_WARM, 1, 1)))
        p_w, _ = predict(model, Xw, Vw, mu, sd)
        lstm_c = torch.sqrt(((p_w - Yw) ** 2).sum(-1)).mean(0).numpy()

        return {"KF-CV": kf_c, "EKF": ekf_c, "LSTM": lstm_c}

    ox, oy, _, _ = generate_true_trajectory(
        Q_CHARGE, MASS, BZ, 0.4, -0.4, 1.0, 0.0, DT, N_STEPS)

    tracks = {
        "centred (0.0, 0.0)": warmup_curves(px, py, 800000),
        "off-centre (0.4, -0.4)": warmup_curves(ox, oy, 810000),
    }

    print(f"\n  WARMUP, no gaps, {N_WARM} trials per track")
    for tname, warm in tracks.items():
        steadies = {k: v[steady_lo:steady_hi].mean() for k, v in warm.items()}
        print(f"\n  --- {tname} ---")
        print(f"  error at step k relative to steady state "
              f"(steps {steady_lo}-{steady_hi}):")
        print(f"  {'step':>6} {'KF-CV':>9} {'EKF':>9} {'LSTM':>9}")
        for k in [2, 5, 10, 20, 40, 80, 160]:
            row = f"  {k:6d}"
            for name in ("KF-CV", "EKF", "LSTM"):
                row += f" {warm[name][k]/steadies[name]:8.2f}x"
            print(row)
        print("  warmup length (first step within 1.2x of steady state):")
        for name in ("KF-CV", "EKF", "LSTM"):
            w, steady = warmup_length(warm[name])
            print(f"    {name:6s} step {str(w):>4}   "
                  f"steady-state error {steady:.5f}")

    c_l = tracks["centred (0.0, 0.0)"]["LSTM"]
    o_l = tracks["off-centre (0.4, -0.4)"]["LSTM"]
    c_s = c_l[steady_lo:steady_hi].mean()
    o_s = o_l[steady_lo:steady_hi].mean()
    early_c = (c_l[:10] / c_s).mean()
    early_o = (o_l[:10] / o_s).mean()
    print("\n  CONFOUND CHECK: LSTM mean error over steps 0-10, relative to "
          "its own steady state")
    print(f"    centred    {early_c:.2f}x")
    print(f"    off-centre {early_o:.2f}x")
    if abs(early_o - early_c) / max(early_c, 1e-9) > 0.25:
        print("    -> DIFFERS by more than 25%. The centred track flatters the")
        print("       LSTM because (0,0) is the centre of its training")
        print("       distribution. Report the OFF-CENTRE warmup.")
    else:
        print("    -> comparable. Confound ruled out; either track is honest.")

    print("\n  Interpretation: a method vulnerable to early gaps should show a")
    print("  LONG warmup, since that is the convergence an early gap disrupts.")
    print("  A method immune to early gaps should saturate almost immediately.")

    plt.rcParams.update({"font.size": 12, "axes.labelsize": 14})
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    labels = [c[0] for c in conditions]
    x = np.arange(len(labels))
    width = 0.26
    for offset, (key, label, colour) in zip(
            [-width, 0, width],
            [("kf", "KF-CV", "#1b1b1b"), ("ekf", "EKF", "#7F77DD"),
             ("lstm", "LSTM", "#D85A30")]):
        means = [results[n][key].mean() for n in labels]
        sems = [results[n][key].std(ddof=1) / np.sqrt(N_EVAL) for n in labels]
        bars = ax.bar(x + offset, means, width, yerr=sems, capsize=3,
                      color=colour, label=label)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m * 1.35, f"{m:.3f}",
                    ha="center", va="bottom", fontsize=7.5, rotation=90,
                    color=colour)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.axvline(len(labels) - 1.5, color="gray", ls="--", lw=1.2)
    ax.set_xlabel(f"position of a {GAP_LEN}-step gap")
    ax.set_ylabel("error over final 100 steps")
    ax.legend(loc="upper left", framealpha=0.95)
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig("gap_placement.png", dpi=200)

    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax2, (tname, warm) in zip(axes2, tracks.items()):
        st = {k: v[steady_lo:steady_hi].mean() for k, v in warm.items()}
        for name, colour, ls in [("KF-CV", "#1b1b1b", "-"),
                                 ("EKF", "#7F77DD", "--"),
                                 ("LSTM", "#D85A30", "-.")]:
            ax2.plot(np.arange(200), warm[name][:200] / st[name],
                     color=colour, ls=ls, lw=1.6, label=name)
        ax2.axhline(1.2, color="gray", ls=":",
                    lw=1.2, label="1.2x steady state")
        ax2.set_yscale("log")
        ax2.set_xlabel("time step")
        ax2.set_title(tname, fontsize=12)
        ax2.grid(True, which="both", alpha=0.25)
    axes2[0].set_ylabel("error relative to steady state")
    axes2[0].legend()
    plt.tight_layout()
    plt.savefig("warmup.png", dpi=200)
    print("\n  saved gap_placement.png and warmup.png")
