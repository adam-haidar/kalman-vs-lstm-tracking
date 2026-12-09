"""Extended Kalman filter that estimates the curvature omega, plus the KF-rot control."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from tracking.kalman_filter import (
    BURN_IN,
    BZ,
    DT,
    MASS,
    N_STEPS,
    OMEGA,
    Q_CHARGE,
    SIGMA,
    SPEED,
    VX0,
    VY0,
    X0,
    Y0,
    build_Q,
    initialise_state,
    mean_position_error,
    run_kalman_filter,
)
from tracking.kalman_filter import (
    SIGMA_A as KF_SIGMA_A,
)
from tracking.simulate_trajectory import add_measurement_noise, generate_true_trajectory

matplotlib.use("Agg")


OMEGA_EPS = 0.02


def f_known_omega(x, omega, dt):
    """Exact rotation step with omega supplied externally."""
    px, py, vx, vy = x
    c, s = np.cos(omega * dt), np.sin(omega * dt)
    return np.array([
        px + (vx * s - vy * (c - 1.0)) / omega,
        py + (vy * s + vx * (c - 1.0)) / omega,
        vx * c + vy * s,
        vy * c - vx * s,
    ])


def jacobian_known_omega(omega, dt):
    """Constant Jacobian of the known-omega transition."""
    c, s = np.cos(omega * dt), np.sin(omega * dt)
    return np.array([
        [1.0, 0.0,  s / omega, -(c - 1.0) / omega],
        [0.0, 1.0,  (c - 1.0) / omega, s / omega],
        [0.0, 0.0,  c,   s],
        [0.0, 0.0, -s,   c],
    ])


def f_augmented(x, dt):
    """Nonlinear state transition with omega as the fifth state variable."""
    px, py, vx, vy, w = x
    c, s = np.cos(w * dt), np.sin(w * dt)

    if abs(w) < OMEGA_EPS:
        s_over_w = dt - (w**2) * dt**3 / 6.0
        cm1_over_w = -w * dt**2 / 2.0
    else:
        s_over_w = s / w
        cm1_over_w = (c - 1.0) / w

    return np.array([
        px + vx * s_over_w - vy * cm1_over_w,
        py + vy * s_over_w + vx * cm1_over_w,
        vx * c + vy * s,
        vy * c - vx * s,
        w,
    ])


def jacobian_augmented(x, dt):
    """Analytic Jacobian of f_augmented, with a series expansion for small omega."""
    px, py, vx, vy, w = x
    c, s = np.cos(w * dt), np.sin(w * dt)

    J = np.zeros((5, 5))
    J[0, 0] = 1.0
    J[1, 1] = 1.0
    J[4, 4] = 1.0

    if abs(w) < OMEGA_EPS:
        s_over_w = dt - (w**2) * dt**3 / 6.0
        cm1_over_w = -w * dt**2 / 2.0
        dpx_dw = -vx * w * dt**3 / 3.0 + vy * dt**2 / 2.0
        dpy_dw = -vy * w * dt**3 / 3.0 - vx * dt**2 / 2.0
    else:
        s_over_w = s / w
        cm1_over_w = (c - 1.0) / w
        N1 = vx * s - vy * (c - 1.0)
        N2 = vy * s + vx * (c - 1.0)
        dpx_dw = (w * dt * (vx * c + vy * s) - N1) / w**2
        dpy_dw = (w * dt * (vy * c - vx * s) - N2) / w**2

    J[0, 2] = s_over_w
    J[0, 3] = -cm1_over_w
    J[1, 2] = cm1_over_w
    J[1, 3] = s_over_w

    J[2, 2] = c
    J[2, 3] = s
    J[3, 2] = -s
    J[3, 3] = c

    J[0, 4] = dpx_dw
    J[1, 4] = dpy_dw
    J[2, 4] = dt * (vy * c - vx * s)
    J[3, 4] = -dt * (vy * s + vx * c)

    return J


def jacobian_numerical(f, x, dt, rel_eps=1e-6):
    """Central-difference Jacobian, used to validate the analytic one."""
    n = len(x)
    J = np.zeros((n, n))
    for i in range(n):
        h = rel_eps * max(abs(x[i]), 1.0)
        d = np.zeros(n)
        d[i] = h
        J[:, i] = (f(x + d, dt) - f(x - d, dt)) / (2 * h)
    return J


H4 = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
H5 = np.array([[1.0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0]])


def run_kf_rot(meas_x, meas_y, dt, sigma, sigma_a, omega, R_floor=1e-12,
               valid=None):
    """Control: linear Kalman filter with the true omega supplied."""
    Q = build_Q(dt, sigma_a)
    J = jacobian_known_omega(omega, dt)
    R = np.eye(2) * max(sigma**2, R_floor)

    if valid is None:
        valid = np.ones(len(meas_x), dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool)
        if not (valid[0] and valid[1]):
            raise ValueError("the first two measurements must be valid")

    x, P = initialise_state(meas_x, meas_y, dt, sigma,
                            omega=omega, speed=SPEED)
    I = np.eye(4)

    n = len(meas_x)
    ex, ey = np.zeros(n), np.zeros(n)
    ex[0], ey[0] = x[0], x[1]

    for k in range(1, n):
        x = f_known_omega(x, omega, dt)
        P = J @ P @ J.T + Q

        if valid[k]:
            z = np.array([meas_x[k], meas_y[k]])
            S = H4 @ P @ H4.T + R
            K = P @ H4.T @ np.linalg.inv(S)
            x = x + K @ (z - H4 @ x)
            P = (I - K @ H4) @ P

        ex[k], ey[k] = x[0], x[1]

    return ex, ey


def run_ekf_augmented(meas_x, meas_y, dt, sigma, sigma_a, sigma_w,
                      omega_guess, omega_var, R_floor=1e-12, valid=None):
    """Extended Kalman filter estimating omega alongside position and velocity."""
    R = np.eye(2) * max(sigma**2, R_floor)
    I = np.eye(5)

    if valid is None:
        valid = np.ones(len(meas_x), dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool)
        if not (valid[0] and valid[1]):
            raise ValueError("the first two measurements must be valid")

    x4, P4 = initialise_state(meas_x, meas_y, dt, sigma,
                              omega=omega_guess, speed=SPEED)
    x = np.concatenate([x4, [omega_guess]])
    P = np.zeros((5, 5))
    P[:4, :4] = P4
    P[4, 4] = omega_var

    Q = np.zeros((5, 5))
    Q[:4, :4] = build_Q(dt, sigma_a)
    Q[4, 4] = sigma_w**2

    n = len(meas_x)
    ex, ey = np.zeros(n), np.zeros(n)
    w_est, w_std, nis = np.zeros(n), np.zeros(n), np.zeros(n)

    ex[0], ey[0] = x[0], x[1]
    w_est[0], w_std[0] = x[4], np.sqrt(P[4, 4])
    nis[0] = np.nan

    for k in range(1, n):
        J = jacobian_augmented(x, dt)
        x = f_augmented(x, dt)
        P = J @ P @ J.T + Q

        if valid[k]:
            z = np.array([meas_x[k], meas_y[k]])
            innov = z - H5 @ x
            S = H5 @ P @ H5.T + R
            S_inv = np.linalg.inv(S)
            K = P @ H5.T @ S_inv

            x = x + K @ innov
            P = (I - K @ H5) @ P
            P = 0.5 * (P + P.T)
            nis[k] = innov @ S_inv @ innov
        else:
            nis[k] = np.nan

        ex[k], ey[k] = x[0], x[1]
        w_est[k] = x[4]
        w_std[k] = np.sqrt(max(P[4, 4], 0.0))

    return ex, ey, w_est, w_std, nis


def make_truth(dt=DT, n_steps=N_STEPS):
    """True trajectory for the default single-particle configuration."""
    return generate_true_trajectory(Q_CHARGE, MASS, BZ, X0, Y0, VX0, VY0, dt, n_steps)


if __name__ == "__main__":
    px, py, _, _ = make_truth()
    print(f"EKF (omega estimated) | dt={DT} true_omega={OMEGA} "
          f"steps={N_STEPS} sigma={SIGMA}")

    rng = np.random.default_rng(0)

    ranges = {
        "normal omega": lambda: rng.uniform(0.2, 3.0),
        "small omega ": lambda: rng.uniform(-1e-5, 1e-5),
        "branch edge ": lambda: rng.uniform(0.5 * OMEGA_EPS, 2 * OMEGA_EPS),
        "negative w  ": lambda: rng.uniform(-3.0, -0.2),
    }
    worst_lin = 0.0
    all_pass = True
    for name, draw in ranges.items():
        worst = 0.0
        for _ in range(500):
            xt = np.concatenate([rng.normal(0, 2, 4), [draw()]])
            Ja = jacobian_augmented(xt, DT)
            Jn = jacobian_numerical(f_augmented, xt, DT)
            worst = max(worst, float(np.max(np.abs(Ja - Jn))))
            worst_lin = max(worst_lin,
                            float(np.max(np.abs(Ja @ xt - f_augmented(xt, DT)))))
        ok = worst < 1e-6
        all_pass &= ok
        print(f"  jacobian [{name}]  {worst:.1e}   {'PASS' if ok else 'FAIL'}")

    print(f"  nonlinearity          {worst_lin:.1e}   "
          f"{'genuinely nonlinear' if worst_lin > 1e-6 else 'STILL LINEAR'}")

    gap = 0.0
    for vx_, vy_ in [(1.0, 0.5), (-2.0, 3.0), (0.1, -0.1)]:
        lo = jacobian_augmented(
            np.array([0, 0, vx_, vy_, OMEGA_EPS * 0.999]), DT)
        hi = jacobian_augmented(
            np.array([0, 0, vx_, vy_, OMEGA_EPS * 1.001]), DT)
        gap = max(gap, float(np.max(np.abs(lo - hi))))
    print(
        f"  branch continuity     {gap:.1e}   {'PASS' if gap < 1e-6 else 'FAIL'}")

    x = np.array([X0, Y0, VX0, VY0, OMEGA])
    dev = 0.0
    for k in range(1, N_STEPS + 1):
        x = f_augmented(x, DT)
        dev = max(dev, abs(x[0] - px[k]), abs(x[1] - py[k]))
    print(
        f"  matches simulator     {dev:.1e}   {'PASS' if dev < 1e-9 else 'FAIL'}")

    ex, ey, w_e, _, _ = run_ekf_augmented(px.copy(), py.copy(), DT, 0.0,
                                          0.0, 0.0, OMEGA, 1e-12)
    pc = mean_position_error(ex, ey, px, py, burn_in=BURN_IN)
    print(
        f"  positive control      {pc:.1e}   {'PASS' if pc < 1e-6 else 'FAIL'}")

    print(f"\n  recovering omega from noisy data (true = {OMEGA}):")
    print(f"  {'prior':>8} {'final est':>12} {'final sd':>10} {'error':>10}")
    for guess in [0.5, 0.8, 1.0, 1.5, 2.0]:
        finals = []
        for s in range(20):
            mx, my = add_measurement_noise(px, py, SIGMA, seed=70000 + s)
            _, _, w_e, w_s, _ = run_ekf_augmented(mx, my, DT, SIGMA, 0.0, 0.0,
                                                  guess, 1.0)
            finals.append((w_e[-1], w_s[-1]))
        fe = np.mean([f[0] for f in finals])
        fs = np.mean([f[1] for f in finals])
        print(f"  {guess:8.2f} {fe:12.5f} {fs:10.5f} {abs(fe - OMEGA):10.2e}")

    best = (None, np.inf)
    for sw in [0.0, 1e-6, 1e-5, 1e-4, 1e-3]:
        errs = []
        for s in range(20):
            mx, my = add_measurement_noise(px, py, SIGMA, seed=71000 + s)
            a, b, _, _, _ = run_ekf_augmented(
                mx, my, DT, SIGMA, 0.0, sw, 0.5, 1.0)
            errs.append(mean_position_error(a, b, px, py, burn_in=BURN_IN))
        m = float(np.mean(errs))
        if m < best[1]:
            best = (sw, m)
    SIGMA_W = best[0]
    print(f"\n  best omega process noise: {SIGMA_W}")

    N_TRIALS = 200
    cv, rot, ekf, raw = [], [], [], []
    for s in range(N_TRIALS):
        mx, my = add_measurement_noise(px, py, SIGMA, seed=72000 + s)
        a1, b1, _ = run_kalman_filter(mx, my, DT, SIGMA, KF_SIGMA_A,
                                      omega=OMEGA, speed=SPEED)
        a2, b2 = run_kf_rot(mx, my, DT, SIGMA, 0.0, OMEGA)
        a3, b3, _, _, _ = run_ekf_augmented(
            mx, my, DT, SIGMA, 0.0, SIGMA_W, 0.5, 1.0)
        cv.append(mean_position_error(a1, b1, px, py, burn_in=BURN_IN))
        rot.append(mean_position_error(a2, b2, px, py, burn_in=BURN_IN))
        ekf.append(mean_position_error(a3, b3, px, py, burn_in=BURN_IN))
        raw.append(mean_position_error(mx, my, px, py, burn_in=BURN_IN))
    cv, rot, ekf, raw = map(np.array, (cv, rot, ekf, raw))

    print(f"\n  {N_TRIALS} trials  (METHODS)")
    print(
        f"    KF-CV   {cv.mean():.5f} +/- {cv.std(ddof=1):.5f}   linear, constant velocity")
    print(
        f"    EKF     {ekf.mean():.5f} +/- {ekf.std(ddof=1):.5f}   nonlinear, omega estimated")
    print(f"    EKF is {cv.mean() / ekf.mean():.2f}x better than KF-CV")
    print("  (CONTROLS)")
    print(
        f"    raw     {raw.mean():.5f} +/- {raw.std(ddof=1):.5f}   no filtering")
    print(
        f"    KF-rot  {rot.mean():.5f} +/- {rot.std(ddof=1):.5f}   omega known (upper bound)")
    print(
        f"    cost of having to estimate omega: {ekf.mean() / rot.mean():.2f}x")

    mx, my = add_measurement_noise(px, py, SIGMA, seed=42)
    a3, b3, w_e, w_s, _ = run_ekf_augmented(
        mx, my, DT, SIGMA, 0.0, SIGMA_W, 0.5, 1.0)
    a2, b2 = run_kf_rot(mx, my, DT, SIGMA, 0.0, OMEGA)
    a1, b1, _ = run_kalman_filter(mx, my, DT, SIGMA, KF_SIGMA_A,
                                  omega=OMEGA, speed=SPEED)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    ax = axes[0]
    ax.plot(px, py, color="tab:blue", lw=1.5, label="true path")
    ax.scatter(mx, my, s=3, color="tab:orange",
               alpha=0.25, label="measurements")
    ax.plot(a1, b1, color="tab:red", lw=1.1, alpha=0.8,
            label="KF-CV (constant velocity)")
    ax.plot(a3, b3, color="tab:purple", lw=1.4, label="EKF (omega estimated)")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Trajectory reconstruction")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    steps = np.arange(len(px))
    ax.plot(steps, w_e, color="tab:purple", lw=1.4, label="EKF estimate")
    ax.fill_between(steps, w_e - 2 * w_s, w_e + 2 * w_s, color="tab:purple",
                    alpha=0.2, label="+/- 2 sd")
    ax.axhline(OMEGA, color="tab:blue", ls="--",
               lw=1.2, label=f"true omega = {OMEGA}")
    ax.axhline(0.5, color="gray", ls=":", lw=1, label="prior guess = 0.5")
    ax.set_ylim(0.0, 1.6)
    ax.set_xlabel("time step")
    ax.set_ylabel("omega")
    ax.set_title("Recovering omega from noisy data")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(steps, np.hypot(mx - px, my - py), color="tab:orange",
            alpha=0.3, lw=0.7, label="raw")
    ax.plot(steps, np.hypot(a1 - px, b1 - py), color="tab:red", lw=1.0,
            label="KF-CV")
    ax.plot(steps, np.hypot(a2 - px, b2 - py), color="tab:green", lw=1.0,
            label="KF-rot (control)")
    ax.plot(steps, np.hypot(a3 - px, b3 - py), color="tab:purple", lw=1.2,
            label="EKF (omega estimated)")
    ax.axvline(BURN_IN, color="gray", ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("time step")
    ax.set_ylabel("positional error (log)")
    ax.set_title("Error over time")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("ekf_step4.png", dpi=150)
    print("  saved ekf_step4.png")
