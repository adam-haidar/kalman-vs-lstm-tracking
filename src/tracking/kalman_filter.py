"""Linear Kalman filter with a constant-velocity model (KF-CV), run on a curved track."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from tracking.simulate_trajectory import add_measurement_noise, generate_true_trajectory

matplotlib.use("Agg")


def build_F(dt):
    """State transition matrix for constant-velocity motion."""
    return np.array([
        [1.0, 0.0, dt,  0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


H = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
])


def build_Q(dt, sigma_a):
    """Process noise for a white-noise-acceleration model."""
    G = np.array([
        [0.5 * dt**2, 0.0],
        [0.0, 0.5 * dt**2],
        [dt, 0.0],
        [0.0, dt],
    ])
    return G @ G.T * sigma_a**2


def initialise_state(meas_x, meas_y, dt, sigma, omega=None, speed=None):
    """Initial state and covariance from the first two measurements."""
    x0 = np.array([
        meas_x[0],
        meas_y[0],
        (meas_x[1] - meas_x[0]) / dt,
        (meas_y[1] - meas_y[0]) / dt,
    ])

    pos_var = sigma**2
    vel_var = 2.0 * sigma**2 / dt**2

    if omega is not None and speed is not None:
        chord_bias = abs(speed * omega * dt) / 2.0
        vel_var += chord_bias**2
        pos_var += (chord_bias * dt)**2

    pos_var = max(pos_var, 1e-18)
    vel_var = max(vel_var, 1e-18)

    P0 = np.diag([pos_var, pos_var, vel_var, vel_var])
    return x0, P0


def run_kalman_filter(meas_x, meas_y, dt, sigma, sigma_a, R_floor=1e-12,
                      omega=None, speed=None, valid=None):
    """Run the constant-velocity Kalman filter; missing hits run predict only."""
    F = build_F(dt)
    Q = build_Q(dt, sigma_a)

    R = np.eye(2) * max(sigma**2, R_floor)

    if valid is None:
        valid = np.ones(len(meas_x), dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool)
        if not (valid[0] and valid[1]):
            raise ValueError(
                "the first two measurements must be valid: initialise_state "
                "estimates initial velocity from meas[0] and meas[1]")

    x, P = initialise_state(meas_x, meas_y, dt, sigma,
                            omega=omega, speed=speed)
    I = np.eye(4)

    n = len(meas_x)
    est_x = np.zeros(n)
    est_y = np.zeros(n)
    nis = np.zeros(n)

    est_x[0], est_y[0] = x[0], x[1]
    nis[0] = np.nan

    for k in range(1, n):
        x = F @ x
        P = F @ P @ F.T + Q

        if valid[k]:
            z = np.array([meas_x[k], meas_y[k]])
            innovation = z - H @ x
            S = H @ P @ H.T + R
            S_inv = np.linalg.inv(S)
            K = P @ H.T @ S_inv

            x = x + K @ innovation
            P = (I - K @ H) @ P
            nis[k] = innovation @ S_inv @ innovation
        else:
            nis[k] = np.nan

        est_x[k], est_y[k] = x[0], x[1]

    return est_x, est_y, nis


def mean_position_error(est_x, est_y, true_x, true_y, burn_in=0):
    """Mean Euclidean distance between estimate and truth after burn_in steps."""
    dx = est_x[burn_in:] - true_x[burn_in:]
    dy = est_y[burn_in:] - true_y[burn_in:]
    return float(np.mean(np.sqrt(dx**2 + dy**2)))


Q_CHARGE = 1.0
MASS = 1.0
BZ = 1.0
DT = 0.01
SIGMA = 0.05
BURN_IN = 50

OMEGA = Q_CHARGE * BZ / MASS
N_STEPS = int((2 * np.pi / OMEGA) / DT)

X0, Y0 = 0.0, 0.0
VX0, VY0 = 1.0, 0.0

SPEED = np.hypot(VX0, VY0)

SIGMA_A_PHYSICS = SPEED * OMEGA
SIGMA_A = 4.75


def make_truth():
    """True trajectory for the default single-particle configuration."""
    return generate_true_trajectory(
        Q_CHARGE, MASS, BZ, X0, Y0, VX0, VY0, DT, N_STEPS
    )


def single_trial(seed, sigma=SIGMA):
    """One trial: truth, noise, filter, and the resulting errors."""
    px, py, _, _ = make_truth()
    meas_x, meas_y = add_measurement_noise(px, py, sigma, seed=seed)
    est_x, est_y, nis = run_kalman_filter(meas_x, meas_y, DT, sigma, SIGMA_A,
                                          omega=OMEGA, speed=SPEED)

    kf_err = mean_position_error(est_x, est_y, px, py, burn_in=BURN_IN)
    raw_err = mean_position_error(meas_x, meas_y, px, py, burn_in=BURN_IN)

    return {
        "px": px, "py": py,
        "meas_x": meas_x, "meas_y": meas_y,
        "est_x": est_x, "est_y": est_y,
        "nis": nis,
        "kf_err": kf_err,
        "raw_err": raw_err,
    }


if __name__ == "__main__":
    print(f"KF | dt={DT} omega={OMEGA} steps={N_STEPS} sigma={SIGMA} "
          f"sigma_a={SIGMA_A} burn_in={BURN_IN}")

    px, py, _, _ = make_truth()
    pc_x, pc_y, _ = run_kalman_filter(px.copy(), py.copy(), DT, 0.0, SIGMA_A,
                                      omega=OMEGA, speed=SPEED)
    pc = mean_position_error(pc_x, pc_y, px, py, burn_in=BURN_IN)
    print(f"  positive control  {pc:.2e}   {'PASS' if pc < 1e-6 else 'FAIL'}")

    expected_raw = SIGMA * np.sqrt(np.pi / 2)
    trial = single_trial(seed=42)
    ok = abs(trial["raw_err"] - expected_raw) < 0.005
    print(f"  negative control  {trial['raw_err']:.5f} vs {expected_raw:.5f} analytic"
          f"   {'PASS' if ok else 'FAIL'}")

    nis_mean = float(np.nanmean(trial["nis"][BURN_IN:]))
    verdict = "overconfident" if nis_mean > 3 else "underconfident" if nis_mean < 1 else "ok"
    print(f"  NIS               {nis_mean:.2f} (expect ~2.0, {verdict})")

    N_TRIALS = 200
    kf_errs, raw_errs = [], []
    for s_ in range(N_TRIALS):
        t = single_trial(seed=1000 + s_)
        kf_errs.append(t["kf_err"])
        raw_errs.append(t["raw_err"])
    kf_errs, raw_errs = np.array(kf_errs), np.array(raw_errs)

    print(f"  {N_TRIALS} trials:")
    print(f"    raw  {raw_errs.mean():.5f} +/- {raw_errs.std(ddof=1):.5f}")
    print(f"    KF   {kf_errs.mean():.5f} +/- {kf_errs.std(ddof=1):.5f}"
          f"   ({raw_errs.mean()/kf_errs.mean():.2f}x better, "
          f"wins {int((kf_errs < raw_errs).sum())}/{N_TRIALS})")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    ax = axes[0]
    ax.plot(trial["px"], trial["py"], color="tab:blue",
            linewidth=1.5, label="true path")
    ax.scatter(trial["meas_x"], trial["meas_y"], s=4, color="tab:orange",
               alpha=0.35, label="noisy measurements")
    ax.plot(trial["est_x"], trial["est_y"], color="tab:red", linewidth=1.3,
            label="KF estimate")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Standard KF, constant-velocity model (sigma={SIGMA})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    steps = np.arange(len(trial["px"]))
    kf_e = np.hypot(trial["est_x"] - trial["px"], trial["est_y"] - trial["py"])
    raw_e = np.hypot(trial["meas_x"] - trial["px"],
                     trial["meas_y"] - trial["py"])
    ax.plot(steps, raw_e, color="tab:orange", alpha=0.4, linewidth=0.8,
            label="raw measurement error")
    ax.plot(steps, kf_e, color="tab:red", linewidth=1.0, label="KF error")
    ax.axvline(BURN_IN, color="gray", linestyle="--",
               linewidth=1, label="burn-in")
    ax.set_xlabel("time step")
    ax.set_ylabel("positional error")
    ax.set_title("Error over time")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("kalman_step3.png", dpi=150)
    print("  saved kalman_step3.png")
