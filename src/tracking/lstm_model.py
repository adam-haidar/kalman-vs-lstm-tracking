"""Causal LSTM baseline for track reconstruction, with a hit-validity input channel."""

import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from tracking.ekf import make_truth, run_ekf_augmented
from tracking.kalman_filter import (
    BURN_IN,
    DT,
    MASS,
    N_STEPS,
    OMEGA,
    Q_CHARGE,
    SIGMA,
    SPEED,
    mean_position_error,
    run_kalman_filter,
)
from tracking.kalman_filter import (
    SIGMA_A as KF_SIGMA_A,
)
from tracking.simulate_trajectory import add_measurement_noise, generate_true_trajectory

matplotlib.use("Agg")


SEED = 0
OMEGA_RANGE = (0.5, 2.0)
OMEGA_PRIOR = 0.5
OMEGA_PRIOR_VAR = 1.0

TRAIN_RATES = [0.0, 0.05, 0.10, 0.20, 0.40]

EVAL_RATES = [0.0, 0.05, 0.10, 0.20, 0.40]


def make_gap_mask(shape, rate, rng):
    """Boolean mask, False where a hit is deleted at random with the given rate."""
    valid = rng.random(shape) >= rate
    valid[..., 0] = True
    valid[..., 1] = True
    return valid


def make_dataset(n_traj, n_steps, sigma, rng, omega_range=OMEGA_RANGE,
                 rates=None, fixed_omega=None):
    """Simulated tracks with varied curvature: inputs, targets and validity masks."""
    X = np.zeros((n_traj, n_steps + 1, 2), dtype=np.float32)
    Y = np.zeros((n_traj, n_steps + 1, 2), dtype=np.float32)
    V = np.ones((n_traj, n_steps + 1), dtype=bool)

    for i in range(n_traj):
        w = fixed_omega if fixed_omega is not None else rng.uniform(
            *omega_range)
        theta = rng.uniform(0, 2 * np.pi)
        x0, y0 = rng.uniform(-0.5, 0.5, size=2)

        px, py, _, _ = generate_true_trajectory(
            Q_CHARGE, MASS, w * MASS / Q_CHARGE,
            x0, y0, np.cos(theta), np.sin(theta), DT, n_steps
        )
        mx, my = add_measurement_noise(px, py, sigma,
                                       seed=int(rng.integers(1 << 31)))

        X[i, :, 0], X[i, :, 1] = mx, my
        Y[i, :, 0], Y[i, :, 1] = px, py

        if rates:
            r = rates[int(rng.integers(len(rates)))]
            V[i] = make_gap_mask((n_steps + 1,), r, rng)

    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(V)


def normalisation_stats(X, V):
    """Mean and standard deviation over valid measurements only."""
    pts = X[V]
    return pts.mean(0), pts.std(0)


def build_input(X, V, mu, sd):
    """Three-channel network input: normalised x, normalised y, validity flag."""
    Xn = (X - mu) / sd
    Xn = Xn * V.unsqueeze(-1).float()
    return torch.cat([Xn, V.unsqueeze(-1).float()], dim=-1)


class TrackLSTM(nn.Module):
    """Unidirectional LSTM predicting one position per time step."""

    def __init__(self, hidden=64, layers=1):
        """Build the LSTM layer and the linear output head."""
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=3,
            hidden_size=hidden, num_layers=layers,
            batch_first=True, bidirectional=False,
        )
        self.head = nn.Linear(hidden, 2)

    def forward(self, inp):
        """Map a (batch, steps, 3) input to (batch, steps, 2) positions."""
        h, _ = self.lstm(inp)
        return self.head(h)


def train_model(model, X, Y, V, mu, sd, epochs=40, batch=32, lr=1e-3,
                verbose=False):
    """Train with Adam on mean squared error; returns training time in seconds."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = len(X)

    inp = build_input(X, V, mu, sd)
    Yn = (Y - mu) / sd

    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(inp[idx]), Yn[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if verbose and (ep + 1) % 10 == 0:
            print(f"      epoch {ep+1:3d}  loss {total/n:.6f}")
    return time.perf_counter() - t0


@torch.no_grad()
def predict(model, X, V, mu, sd):
    """Predictions in raw units, plus inference time in seconds."""
    inp = build_input(X, V, mu, sd)
    t0 = time.perf_counter()
    out = model(inp) * sd + mu
    return out, time.perf_counter() - t0


def seq_error(pred, true, burn_in=BURN_IN):
    """Mean Euclidean error per trajectory after burn_in steps."""
    d = torch.sqrt(((pred - true) ** 2).sum(-1))
    return d[:, burn_in:].mean(dim=1).numpy()


def paired_stats(a, b):
    """Paired comparison of two per-trial arrays measured on identical trials."""
    d = np.asarray(a) - np.asarray(b)
    sem = d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(sem), float(d.mean() / sem) if sem > 0 else np.nan


def bootstrap_ci(vals, n_boot=10000, rng=None, pct=(2.5, 97.5)):
    """Percentile bootstrap confidence interval for the mean."""
    rng = rng or np.random.default_rng(0)
    vals = np.asarray(vals)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    return tuple(np.percentile(vals[idx].mean(axis=1), pct))


if __name__ == "__main__":
    N_TRAIN = 1200
    N_TEST = 100
    N_EVAL = 100
    SEEDS = [0, 1, 2]

    rng = np.random.default_rng(SEED)
    print(f"LSTM | steps={N_STEPS} sigma={SIGMA} omega_train={OMEGA_RANGE}")
    print(f"  3-channel input, unidirectional, train rates {TRAIN_RATES}")
    print(f"  generating {N_TRAIN} training tracks...")

    Xtr, Ytr, Vtr = make_dataset(
        N_TRAIN, N_STEPS, SIGMA, rng, rates=TRAIN_RATES)
    rng_te = np.random.default_rng(SEED + 12345)
    Xte, Yte, Vte = make_dataset(N_TEST, N_STEPS, SIGMA, rng_te,
                                 rates=TRAIN_RATES)
    mu, sd = normalisation_stats(Xtr, Vtr)

    px, py, _, _ = make_truth()
    rng_ev = np.random.default_rng(SEED + 999)
    filt, eval_inputs = {}, {}

    print(f"  running filters, {N_EVAL} trials per rate...")
    for rate in EVAL_RATES:
        meas, masks, kf_e, ekf_e, raw_e = [], [], [], [], []
        for s in range(N_EVAL):
            mx, my = add_measurement_noise(px, py, SIGMA, seed=600000 + s)
            valid = make_gap_mask((len(px),), rate, rng_ev)

            a1, b1, _ = run_kalman_filter(mx, my, DT, SIGMA, KF_SIGMA_A,
                                          omega=OMEGA, speed=SPEED, valid=valid)
            a2, b2, _, _, _ = run_ekf_augmented(mx, my, DT, SIGMA, 0.0, 0.0,
                                                OMEGA_PRIOR, OMEGA_PRIOR_VAR,
                                                valid=valid)
            kf_e.append(mean_position_error(a1, b1, px, py, burn_in=BURN_IN))
            ekf_e.append(mean_position_error(a2, b2, px, py, burn_in=BURN_IN))
            raw_e.append(mean_position_error(mx, my, px, py, burn_in=BURN_IN))
            meas.append(np.stack([mx, my], -1))
            masks.append(valid)

        filt[rate] = dict(kf=np.array(kf_e), ekf=np.array(ekf_e),
                          raw=np.array(raw_e))
        eval_inputs[rate] = (
            torch.from_numpy(np.stack(meas).astype(np.float32)),
            torch.from_numpy(np.stack(masks)),
            torch.from_numpy(np.tile(
                np.stack([px, py], -1).astype(np.float32), (N_EVAL, 1, 1))),
        )

    print(f"\n  training {len(SEEDS)} models at {N_TRAIN} tracks")
    print(f"  {'seed':>5} {'train s':>8} {'overfit':>8} {'err @0%':>9} "
          f"{'err @40%':>9} {'ratio':>7}")

    per_seed = []
    for sd_i in SEEDS:
        torch.manual_seed(sd_i)
        model = TrackLSTM()
        t_train = train_model(model, Xtr, Ytr, Vtr, mu, sd, epochs=40)

        p_tr, _ = predict(model, Xtr, Vtr, mu, sd)
        p_te, _ = predict(model, Xte, Vte, mu, sd)
        overfit = seq_error(p_te, Yte).mean() / seq_error(p_tr, Ytr).mean()

        errs = []
        for rate in EVAL_RATES:
            Xev, Vev, Yev = eval_inputs[rate]
            p_ev, _ = predict(model, Xev, Vev, mu, sd)
            errs.append(seq_error(p_ev, Yev))
        per_seed.append(errs)

        print(f"  {sd_i:5d} {t_train:8.1f} {overfit:8.2f} {errs[0].mean():9.5f} "
              f"{errs[-1].mean():9.5f} {errs[-1].mean()/errs[0].mean():7.2f}")

    seed_ratios = [e[-1].mean() / e[0].mean() for e in per_seed]
    print(f"\n  ratio across training seeds: "
          f"{np.mean(seed_ratios):.2f} +/- {np.std(seed_ratios, ddof=1):.2f}")

    boot_rng = np.random.default_rng(7)
    lstm_pt = np.mean([e[-1] / e[0] for e in per_seed], axis=0)
    kf_pt = filt[EVAL_RATES[-1]]["kf"] / filt[EVAL_RATES[0]]["kf"]
    ekf_pt = filt[EVAL_RATES[-1]]["ekf"] / filt[EVAL_RATES[0]]["ekf"]

    print(f"\n  per-trial degradation ratio, 0% -> 40% ({N_EVAL} trials)")
    print(f"  {'method':>7} {'mean':>7} {'sd':>7} {'95% CI':>18}")
    for name, pt in [("KF-CV", kf_pt), ("EKF", ekf_pt), ("LSTM", lstm_pt)]:
        lo, hi = bootstrap_ci(pt, rng=boot_rng)
        print(f"  {name:>7} {pt.mean():7.3f} {pt.std(ddof=1):7.3f} "
              f"  [{lo:.3f}, {hi:.3f}]")

    print("\n  paired tests (is the LSTM's degradation genuinely larger?)")
    for name, other in [("EKF", ekf_pt), ("KF-CV", kf_pt)]:
        diff, sem, t = paired_stats(lstm_pt, other)
        verdict = ("significant" if abs(t) > 3
                   else "marginal" if abs(t) > 2 else "NOT significant")
        print(f"    LSTM - {name:5s}: {diff:+.3f} +/- {sem:.3f}   "
              f"t = {t:+6.2f}   {verdict}")

    errs = [np.mean([e[i] for e in per_seed], axis=0)
            for i in range(len(EVAL_RATES))]
    print(f"\n  deletion sweep, averaged over {len(SEEDS)} seeds")
    print(f"  {'rate':>6} {'KF-CV':>9} {'EKF':>9} {'LSTM':>9} {'raw':>9} "
          f"{'LSTM<raw':>9}")
    for i, rate in enumerate(EVAL_RATES):
        f = filt[rate]
        beats = "yes" if errs[i].mean() < f["raw"].mean() else "NO"
        print(f"  {rate:6.2f} {f['kf'].mean():9.5f} {f['ekf'].mean():9.5f} "
              f"{errs[i].mean():9.5f} {f['raw'].mean():9.5f} {beats:>9}")

    plt.rcParams.update({"font.size": 12, "axes.labelsize": 14})
    fig, ax = plt.subplots(figsize=(7, 5.5))
    x = [100 * r for r in EVAL_RATES]
    for label, means, sds, colour, ls, mk in [
        ("KF-CV (constant velocity)",
         [filt[r]["kf"].mean() for r in EVAL_RATES],
         [filt[r]["kf"].std(ddof=1) for r in EVAL_RATES], "#1b1b1b", "-", "o"),
        ("EKF (omega estimated)",
         [filt[r]["ekf"].mean() for r in EVAL_RATES],
         [filt[r]["ekf"].std(ddof=1) for r in EVAL_RATES], "#7F77DD", "--", "s"),
        ("LSTM",
         [e.mean() for e in errs],
         [e.std(ddof=1) for e in errs], "#D85A30", "-.", "D"),
    ]:
        ax.errorbar(x, means, yerr=np.array(sds) / np.sqrt(N_EVAL),
                    marker=mk, ms=6, lw=1.8, ls=ls, capsize=3,
                    color=colour, label=label)
    ax.axhline(filt[EVAL_RATES[0]]["raw"].mean(), color="gray", ls=":", lw=1.5,
               label="raw measurements (no filtering)")
    ax.set_xlabel("hits deleted (%)")
    ax.set_ylabel("mean positional error (simulation units)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig("deletion_sweep.png", dpi=200)
    print("\n  saved deletion_sweep.png")
