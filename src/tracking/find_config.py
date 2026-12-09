"""Search for a multi-particle configuration where occupancy removes enough hits."""

import numpy as np

from tracking.kalman_filter import N_STEPS, SIGMA
from tracking.multi_particle import apply_occupancy, closest_approach, generate_particles

N_EVENTS = 25
PROBE = [1.0, 2.0, 4.0, 8.0]

CONFIGS = [
    ("baseline",          2, (0.5, 2.0), 0.02),
    ("baseline",          3, (0.5, 2.0), 0.02),
    ("narrow omega",      3, (1.2, 2.0), 0.02),
    ("narrow omega",      5, (1.2, 2.0), 0.02),
    ("narrower omega",    3, (1.5, 2.0), 0.02),
    ("narrower omega",    5, (1.5, 2.0), 0.02),
    ("narrow + 8 tracks", 8, (1.2, 2.0), 0.02),
    ("wide vertex",       5, (1.2, 2.0), 0.10),
]


def evaluate(n_p, omega_range, vertex_spread, rng):
    """Hit-loss rate at each probed cell size, and median closest approach."""
    events = [generate_particles(n_p, N_STEPS, SIGMA, rng,
                                 omega_range=omega_range,
                                 vertex_spread=vertex_spread)
              for _ in range(N_EVENTS)]

    rates = []
    for d_over_sigma in PROBE:
        d = d_over_sigma * SIGMA
        rates.append(np.mean([1 - apply_occupancy(t, d, rng).mean()
                              for t, _, _ in events]))

    mins = []
    for t, _, _ in events:
        mins.extend(v[0] for v in closest_approach(t).values())

    return rates, float(np.median(mins))


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    print("CONFIGURATION FINDER")
    print(f"  {N_EVENTS} events per configuration, sigma = {SIGMA}")
    print("  target: ~5% dropped at d/sigma=2, 15-25% at d/sigma=8")
    print()
    header = "  " + f"{'config':>18} {'n':>3} {'omega':>12} {'spread':>7}"
    header += "".join(f"{'d/s=' + str(p):>9}" for p in PROBE)
    header += f"{'median sep':>12}"
    print(header)

    for label, n_p, om, vs in CONFIGS:
        rates, med = evaluate(n_p, om, vs, rng)
        row = f"  {label:>18} {n_p:3d} {str(om):>12} {vs:7.2f}"
        row += "".join(f"{100*r:8.1f}%" for r in rates)
        row += f"{med:12.3f}"
        print(row)

    print()
    print("  Choose on the range the FULL sweep spans, not a single probe")
    print("  point: the sweep needs to reach a drop rate high enough for the")
    print("  methods to separate, and Phase 2 put that around 20%.")
    print()
    print("  Prefer a WIDER omega range where the cost is small, so the EKF's")
    print("  estimation task stays genuinely hard rather than being narrowed")
    print("  into a near-known value.")
    print()
    print("  Do NOT prefer fewer particles. Runtime scaling with particle")
    print("  count is one of the measurements, so more tracks make that")
    print("  result better, and 8 tracks is closer to real pile-up than 2-3.")
