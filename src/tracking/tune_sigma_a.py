"""Process-noise sweep for the constant-velocity Kalman filter."""

import numpy as np

from tracking.kalman_filter import (
    BURN_IN,
    DT,
    OMEGA,
    SIGMA,
    SIGMA_A,
    SIGMA_A_PHYSICS,
    SPEED,
    make_truth,
    mean_position_error,
    run_kalman_filter,
)
from tracking.simulate_trajectory import add_measurement_noise

N_TRIALS = 10

CANDIDATES = [0.01, 0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 4.75, 5.5, 7.0, 10.0, 100.0]

SEED_BASE = 2000


def sweep(px, py, candidates=CANDIDATES, n_trials=N_TRIALS, verbose=True):
    """Mean filter error for each candidate sigma_a; returns the best value."""
    best = (None, np.inf)

    for sa in candidates:
        errs = []
        for s in range(n_trials):
            meas_x, meas_y = add_measurement_noise(px, py, SIGMA,
                                                   seed=SEED_BASE + s)
            est_x, est_y, _ = run_kalman_filter(meas_x, meas_y, DT, SIGMA, sa,
                                                omega=OMEGA, speed=SPEED)
            errs.append(mean_position_error(est_x, est_y, px, py,
                                            burn_in=BURN_IN))

        mean_err = float(np.mean(errs))
        spread = float(np.std(errs, ddof=1))

        if mean_err < best[1]:
            best = (sa, mean_err)

        if verbose:
            marker = "  <- physics value" if abs(sa -
                                                 SIGMA_A_PHYSICS) < 1e-9 else ""
            print(f"  sigma_a = {sa:7.2f} -> mean error {mean_err:.5f} "
                  f"+/- {spread:.5f}{marker}")

    return best


if __name__ == "__main__":

    print("TUNING sigma_a FOR THE CONSTANT-VELOCITY KALMAN FILTER")

    print(
        f"conditions : dt={DT}  sigma={SIGMA}  omega={OMEGA}  burn_in={BURN_IN}")
    print(
        f"trials     : {N_TRIALS} per candidate, seeds {SEED_BASE}-{SEED_BASE + N_TRIALS - 1}")
    print(f"physics     : v*omega = {SIGMA_A_PHYSICS}")
    print(f"hardcoded   : SIGMA_A = {SIGMA_A}")
    print()

    px, py, _, _ = make_truth()

    best_sa, best_err = sweep(px, py)

    print()
    print(f"best: sigma_a = {best_sa} (mean error {best_err:.5f})")
    print(f"inflation over physics value: {best_sa / SIGMA_A_PHYSICS:.2f}x")

    if abs(best_sa - SIGMA_A) > 1e-9:
        print()
        print(f"*** MISMATCH: sweep says {best_sa}, "
              f"kalman_filter.py has SIGMA_A = {SIGMA_A}")
        print("*** Update SIGMA_A, or re-check whether conditions changed.")
    else:
        print("hardcoded SIGMA_A matches the sweep.")
