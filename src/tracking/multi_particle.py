"""Several particles from a common vertex, and hit loss from detector occupancy."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from tracking.kalman_filter import DT, MASS, N_STEPS, Q_CHARGE, SIGMA
from tracking.simulate_trajectory import add_measurement_noise, generate_true_trajectory

matplotlib.use("Agg")


OMEGA_RANGE = (1.2, 2.0)
VERTEX_SPREAD = 0.02
DEFAULT_N_PARTICLES = 8
PROTECT_FIRST = 2


def generate_particles(n_particles=DEFAULT_N_PARTICLES, n_steps=N_STEPS,
                       sigma=SIGMA, rng=None,
                       omega_range=OMEGA_RANGE, vertex_spread=VERTEX_SPREAD):
    """Particles from a common vertex: true positions, measurements and omegas."""
    rng = rng if rng is not None else np.random.default_rng()

    truths = np.zeros((n_particles, n_steps + 1, 2))
    meas = np.zeros((n_particles, n_steps + 1, 2))
    omegas = np.zeros(n_particles)

    vx0, vy0 = rng.normal(0, vertex_spread, size=2)
    offset = rng.uniform(0, 2 * np.pi)

    for i in range(n_particles):
        w = rng.uniform(*omega_range)
        theta = offset + 2 * np.pi * i / n_particles
        x0, y0 = np.array([vx0, vy0]) + rng.normal(0, vertex_spread, size=2)

        px, py, _, _ = generate_true_trajectory(
            Q_CHARGE, MASS, w * MASS / Q_CHARGE,
            x0, y0, np.cos(theta), np.sin(theta), DT, n_steps
        )
        mx, my = add_measurement_noise(px, py, sigma,
                                       seed=int(rng.integers(1 << 31)))

        truths[i, :, 0], truths[i, :, 1] = px, py
        meas[i, :, 0], meas[i, :, 1] = mx, my
        omegas[i] = w

    return truths, meas, omegas


def apply_occupancy(truths, cell_size, rng, protect_first=PROTECT_FIRST):
    """Validity mask with hits removed where two particles share a detector cell."""
    n_p, n_s, _ = truths.shape
    valid = np.ones((n_p, n_s), dtype=bool)

    if cell_size <= 0:
        return valid

    for i in range(n_p):
        for j in range(i + 1, n_p):
            d = np.linalg.norm(truths[i] - truths[j], axis=-1)
            close = d < cell_size
            if not close.any():
                continue
            i_loses = rng.random(n_s) < 0.5
            valid[i][close & i_loses] = False
            valid[j][close & ~i_loses] = False

    valid[:, :protect_first] = True
    return valid


def closest_approach(truths):
    """Minimum true separation, and the step where it occurs, for each pair."""
    out = {}
    n_p = len(truths)
    for i in range(n_p):
        for j in range(i + 1, n_p):
            d = np.linalg.norm(truths[i] - truths[j], axis=-1)
            out[(i, j)] = (float(d.min()), int(d.argmin()))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N_EVENTS = 40
    CELL_SIZES = [d * SIGMA for d in [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0]]

    print("PHASE 3 DIAGNOSTIC: does occupancy actually fire?")
    print(f"  vertex spread {VERTEX_SPREAD}, omega range {OMEGA_RANGE}, "
          f"{N_EVENTS} events per point")
    print(f"  radii range {1/OMEGA_RANGE[1]:.2f} to {1/OMEGA_RANGE[0]:.2f}")

    for n_p in [3, DEFAULT_N_PARTICLES]:
        events = [generate_particles(n_p, N_STEPS, SIGMA, rng)
                  for _ in range(N_EVENTS)]

        print(f"\n  --- {n_p} particles ---")
        print(f"  {'cell':>6} {'d/sigma':>8} {'dropped':>9} "
              f"{'first 1/4':>12} {'last 1/4':>10}")
        for d in CELL_SIZES:
            drop, early, late = [], [], []
            for truths, _, _ in events:
                valid = apply_occupancy(truths, d, rng)
                drop.append(1 - valid.mean())
                q = valid.shape[1] // 4
                early.append(1 - valid[:, :q].mean())
                late.append(1 - valid[:, -q:].mean())
            print(f"  {d:6.2f} {d/SIGMA:8.1f} {100*np.mean(drop):8.1f}% "
                  f"{100*np.mean(early):12.1f}% {100*np.mean(late):9.1f}%")

        mins = []
        for truths, _, _ in events:
            mins.extend(v[0] for v in closest_approach(truths).values())
        mins = np.array(mins)
        print(f"  closest approach per pair: median {np.median(mins):.3f}, "
              f"10th pct {np.percentile(mins, 10):.3f}, min {mins.min():.3f}")

    rng_plot = np.random.default_rng(3)
    truths, meas, omegas = generate_particles(4, N_STEPS, SIGMA, rng_plot)
    valid = apply_occupancy(truths, 8 * SIGMA, rng_plot)

    fig, ax = plt.subplots(figsize=(7, 7))
    colours = ["#1b1b1b", "#7F77DD", "#D85A30", "#1D9E75"]
    for i in range(4):
        ax.plot(truths[i, :, 0], truths[i, :, 1], color=colours[i], lw=1.4,
                label=f"particle {i} (omega={omegas[i]:.2f})")
        lost = ~valid[i]
        ax.scatter(truths[i, lost, 0], truths[i, lost, 1], s=14,
                   facecolors="none", edgecolors=colours[i], lw=0.8)
    ax.scatter([truths[0, 0, 0]], [truths[0, 0, 1]], marker="*", s=160,
               color="black", zorder=5, label="vertex")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig("multi_particle_geometry.png", dpi=150)
    print(f"\n  saved multi_particle_geometry.png "
          f"(open circles mark lost hits, cell size {8*SIGMA:.2f})")
