"""Check that zero cell size is an exact no-op through the occupancy pipeline."""

import matplotlib
import numpy as np

from tracking.ekf import run_ekf_augmented
from tracking.kalman_filter import (
    BURN_IN,
    DT,
    N_STEPS,
    OMEGA,
    SIGMA,
    SPEED,
    mean_position_error,
    run_kalman_filter,
)
from tracking.kalman_filter import (
    SIGMA_A as KF_SIGMA_A,
)
from tracking.lstm_model import OMEGA_PRIOR, OMEGA_PRIOR_VAR
from tracking.multi_particle import (
    DEFAULT_N_PARTICLES,
    OMEGA_RANGE,
    VERTEX_SPREAD,
    apply_occupancy,
    closest_approach,
    generate_particles,
)

matplotlib.use("Agg")


N_EVENTS = 20


def run_filters(truths, meas, omegas=None, valid=None):
    """Run both filters on every particle of an event."""
    kf, ekf, om = [], [], []
    for i in range(len(truths)):
        tx, ty = truths[i, :, 0], truths[i, :, 1]
        mx, my = meas[i, :, 0], meas[i, :, 1]
        v = None if valid is None else valid[i]

        if v is None:
            a1, b1, _ = run_kalman_filter(mx, my, DT, SIGMA, KF_SIGMA_A,
                                          omega=OMEGA, speed=SPEED)
            a2, b2, we, _, _ = run_ekf_augmented(
                mx, my, DT, SIGMA, 0.0, 0.0, OMEGA_PRIOR, OMEGA_PRIOR_VAR)
        else:
            a1, b1, _ = run_kalman_filter(mx, my, DT, SIGMA, KF_SIGMA_A,
                                          omega=OMEGA, speed=SPEED, valid=v)
            a2, b2, we, _, _ = run_ekf_augmented(
                mx, my, DT, SIGMA, 0.0, 0.0, OMEGA_PRIOR, OMEGA_PRIOR_VAR,
                valid=v)

        kf.append(mean_position_error(a1, b1, tx, ty, burn_in=BURN_IN))
        ekf.append(mean_position_error(a2, b2, tx, ty, burn_in=BURN_IN))
        om.append(we[-1] - (1.0 if omegas is None else omegas[i]))
    return np.array(kf), np.array(ekf), np.array(om)


if __name__ == "__main__":
    print("OCCUPANCY GATE")
    print(f"  {DEFAULT_N_PARTICLES} particles, omega {OMEGA_RANGE}, "
          f"vertex spread {VERTEX_SPREAD}, {N_EVENTS} events")

    rng = np.random.default_rng(0)
    events = []
    for _ in range(N_EVENTS):
        truths, meas, omegas = generate_particles(
            DEFAULT_N_PARTICLES, N_STEPS, SIGMA, rng)
        events.append((truths, meas, omegas))

    print("\n  GATE 1: cell_size = 0 vs no mask at all (must be identical)")
    worst_kf = worst_ekf = 0.0
    n_dropped = 0
    for truths, meas, _ in events:
        rng_g = np.random.default_rng(1)
        valid = apply_occupancy(truths, 0.0, rng_g)
        n_dropped += int((~valid).sum())

        kf_a, ekf_a, _ = run_filters(truths, meas, valid=valid)
        kf_b, ekf_b, _ = run_filters(truths, meas, valid=None)
        worst_kf = max(worst_kf, float(np.max(np.abs(kf_a - kf_b))))
        worst_ekf = max(worst_ekf, float(np.max(np.abs(ekf_a - ekf_b))))

    print(f"    hits dropped at cell_size=0: {n_dropped}  "
          f"{'PASS' if n_dropped == 0 else 'FAIL'}")
    print(f"    max |masked - unmasked| KF-CV: {worst_kf:.2e}  "
          f"{'PASS' if worst_kf == 0.0 else 'FAIL'}")
    print(f"    max |masked - unmasked| EKF:   {worst_ekf:.2e}  "
          f"{'PASS' if worst_ekf == 0.0 else 'FAIL'}")

    print("\n  GATE 2: a large cell size must change the answer")
    rng_g = np.random.default_rng(2)
    truths, meas, _ = events[0]
    valid_big = apply_occupancy(truths, 8 * SIGMA, rng_g)
    kf_a, ekf_a, om_a = run_filters(truths, meas, omegas=events[0][2],
                                    valid=valid_big)
    kf_b, ekf_b, om_b = run_filters(truths, meas, omegas=events[0][2],
                                    valid=None)
    drop_frac = 1 - valid_big.mean()
    print(f"    dropped {100*drop_frac:.1f}% of hits")
    print(f"    KF-CV error {kf_b.mean():.5f} -> {kf_a.mean():.5f}   "
          f"{'PASS' if kf_a.mean() != kf_b.mean() else 'FAIL - mask not applied'}")
    print(f"    EKF   error {ekf_b.mean():.5f} -> {ekf_a.mean():.5f}   "
          f"{'PASS' if ekf_a.mean() != ekf_b.mean() else 'FAIL - mask not applied'}")
    print(f"    EKF omega error {np.abs(om_b).mean():.5f} -> "
          f"{np.abs(om_a).mean():.5f}")

    print("\n  REASONABLENESS (not a gate: different track ensemble)")
    kf_all, ekf_all, om_all = [], [], []
    for truths, meas, omegas in events:
        a, b, c = run_filters(truths, meas, omegas=omegas, valid=None)
        kf_all.extend(a)
        ekf_all.extend(b)
        om_all.extend(c)
    kf_all, ekf_all, om_all = map(np.array, (kf_all, ekf_all, om_all))
    print(f"    KF-CV {kf_all.mean():.5f} +/- {kf_all.std(ddof=1):.5f}   "
          f"(single-track reference 0.02155)")
    print(f"    EKF   {ekf_all.mean():.5f} +/- {ekf_all.std(ddof=1):.5f}   "
          f"(single-track reference 0.01003)")
    print(f"    EKF omega error {np.abs(om_all).mean():.5f} "
          f"(vs each particle's OWN omega)")

    print("\n  WHERE OCCUPANCY REMOVES HITS (predicted early; measured BIMODAL)")
    print(f"  {'d/sigma':>8} {'dropped':>9} {'1st qtr':>9} {'2nd qtr':>9} "
          f"{'3rd qtr':>9} {'4th qtr':>9}")
    for d_over_s in [1.0, 2.0, 4.0, 8.0]:
        rng_q = np.random.default_rng(3)
        qs = np.zeros(4)
        tot = 0.0
        for truths, _, _ in events:
            valid = apply_occupancy(truths, d_over_s * SIGMA, rng_q)
            tot += 1 - valid.mean()
            q = valid.shape[1] // 4
            for k in range(4):
                seg = valid[:, k*q:(k+1)*q]
                qs[k] += 1 - seg.mean()
        tot /= len(events)
        qs /= len(events)
        print(f"  {d_over_s:8.1f} {100*tot:8.1f}% " +
              " ".join(f"{100*x:8.1f}%" for x in qs))

    mins = []
    for truths, _, _ in events:
        mins.extend(v[0] for v in closest_approach(truths).values())
    print(f"\n  closest approach per pair: median {np.median(mins):.3f}, "
          f"10th pct {np.percentile(mins, 10):.3f}")
