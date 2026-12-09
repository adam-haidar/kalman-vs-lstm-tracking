# Kalman Filter vs LSTM for Particle Track Reconstruction

[![tests](https://github.com/adam-haidar/kalman-vs-lstm-tracking/actions/workflows/tests.yml/badge.svg)](https://github.com/adam-haidar/kalman-vs-lstm-tracking/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A small, self-contained study comparing classical filtering and a neural network for reconstructing the path of a charged particle curving in a magnetic field, from noisy and incomplete detector hits.

Three methods are compared on identical data:

| Method | What it assumes |
|---|---|
| **KF-CV**: linear Kalman filter | Straight-line (constant-velocity) motion. Deliberately wrong for a curved track, so the cost of model mismatch can be measured. |
| **EKF**: Extended Kalman filter | The correct circular motion, with the curvature ω (i.e. the momentum) **estimated from the data** as part of the state. |
| **LSTM**: recurrent neural network | Nothing explicit. Learns from simulated tracks. Unidirectional (causal), so it sees the same information as the filters. |

Built during the Sci-MI Electrical Engineering Mentorship Program (summer 2026) and presented as a poster at the program's research symposium.

![Three methods on the same noisy track](figures/lstm_step5.png)

## Key results

Single track, σ = 0.05, 200 noisy trials, mean position error after a 50-step burn-in (lower is better):

| Method | Mean error | vs raw hits |
|---|---|---|
| Raw measurements (no filtering) | 0.0627 | 1.0x |
| KF-CV (constant velocity) | 0.0216 | 2.9x better |
| **EKF (ω estimated)** | **0.0096** | **6.5x better** |
| KF-rot (ω known, control only) | 0.0072 | upper bound |

- **The EKF is 2.3x more accurate than the linear filter.** Having to estimate ω costs only 1.33x compared with being told the true value.
- **The EKF recovers the curvature from a wrong starting guess.** Starting from ω = 0.5, 0.8, 1.5 or 2.0 it converges to the true ω = 1.0 within about 0.002.
- **The textbook noise setting is wrong here.** The physics-motivated process noise (σₐ = vω) is about 5x too small, because curvature is a *systematic* model error, not random noise. The measured inflation scales as dt^-0.41 (predicted dt^-0.5).

### When hits go missing, *when* matters more than *how many*

![Effect of a 100-step gap at different positions](figures/gap_placement.png)

- **Only the EKF is hurt by an early gap** (error 0.006 → 0.019, about 3x), because early hits are what let it converge ω. KF-CV and the LSTM are essentially unaffected by gap position.
- **During a total blackout the ranking reverses.** With no hits arriving, the EKF coasts on its learned curvature (error 0.009), while KF-CV drifts off in a straight line (0.247) and the LSTM has no model to coast on (0.423).
- Takeaway: vulnerability to data loss depends on **how long a method takes to converge** relative to when data disappears, not on how large its initial error is.

The repository also contains a multi-particle **detector occupancy** study, in which hits are lost when two particles pass through the same detector cell.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/adam-haidar/kalman-vs-lstm-tracking.git
cd kalman-vs-lstm-tracking
pip install -e .            # filters and simulator (NumPy, Matplotlib)
pip install -e ".[lstm]"    # adds PyTorch for the LSTM experiments
pip install -e ".[dev]"     # adds pytest and ruff for development
```

## Usage

As a library:

```python
from tracking.kalman_filter import make_truth, run_kalman_filter, mean_position_error, DT, SIGMA, SIGMA_A
from tracking.simulate_trajectory import add_measurement_noise

px, py, _, _ = make_truth()
mx, my = add_measurement_noise(px, py, SIGMA, seed=0)
est_x, est_y, _ = run_kalman_filter(mx, my, DT, SIGMA, SIGMA_A)
print(mean_position_error(est_x, est_y, px, py, burn_in=50))
```

To reproduce the experiments (each prints its results and saves a figure in the current folder):

| Command | What it does | Runtime |
|---|---|---|
| `python -m tracking.kalman_filter` | KF-CV vs raw hits, with positive and negative controls | ~5 s |
| `python -m tracking.ekf` | KF-CV vs EKF vs KF-rot over 200 trials | ~15 s |
| `python -m tracking.tune_sigma_a` | Process-noise sweep for the KF | ~5 s |
| `python -m tracking.lstm_model` | Trains the LSTM and compares all three methods | needs `[lstm]` |
| `python -m tracking.gap_placement` | Missing-data gap experiment | needs `[lstm]` |
| `python -m tracking.multi_particle` | Multi-particle geometry and occupancy rates | ~5 s |
| `python -m tracking.occupancy_matched` | Occupancy vs uniform hit loss at matched rates | needs `[lstm]` |

## Project structure

```
src/tracking/
  simulate_trajectory.py   charged particle in a uniform magnetic field + Gaussian hit noise
  kalman_filter.py         linear constant-velocity Kalman filter (KF-CV), with missing-hit support
  tune_sigma_a.py          process-noise sweep for the KF
  ekf.py                   Extended Kalman filter estimating omega; KF-rot control
  lstm_model.py            causal LSTM baseline with a "hit valid" input channel
  gap_placement.py         where a missing-data gap occurs vs how much data is missing
  multi_particle.py        several particles from a common vertex + detector occupancy
  find_config.py           chooses a configuration where occupancy actually matters
  occupancy_gate.py        exact no-op check before the occupancy experiments
  occupancy_matched.py     occupancy loss vs uniform loss at matched rates
tests/                     unit tests (pytest)
figures/                   plots produced by the experiments
.github/workflows/         continuous integration: lint + tests on Python 3.10 to 3.12
```

## Testing

```bash
pytest       # unit tests
ruff check   # linting
```

The tests check the physics of the simulator (speed conservation, radius = v/ω), that each filter beats the raw measurements, the EKF's analytic Jacobian against finite differences (including the small-ω branch), recovery of ω from a wrong prior, and the occupancy model. The LSTM test runs when PyTorch is installed and is skipped otherwise. Continuous integration runs the full suite, including the LSTM test, on every push.

## Design choices worth knowing

- **Fair comparison.** The LSTM is unidirectional, so like the filters it only uses past hits. It is trained on a range of curvatures, so it cannot memorise one, and it receives the same "this hit is missing" flag the filters use.
- **Positive and negative controls.** Every filter is checked on noiseless data (it must track perfectly) and against raw hits before any comparison is reported.
- **Honest EKF.** An earlier version treated ω as known, which made the model linear. The current EKF puts ω inside the state, so the linearisation is a real approximation.
- **Scope.** Hit-to-track association is deliberately out of scope. Each track's hits are assumed to be known.

## Author

**Adam Haidar**, engineering student at INSA Rouen Normandie (Global INSA).
Research mentorship: Matthew Hankins, University of Maryland, through Sci-MI.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)
