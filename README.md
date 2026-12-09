# kalman-vs-lstm-tracking

[![tests](https://github.com/adam-haidar/kalman-vs-lstm-tracking/actions/workflows/tests.yml/badge.svg)](https://github.com/adam-haidar/kalman-vs-lstm-tracking/actions/workflows/tests.yml)

I built this during the Sci-MI Electrical Engineering Mentorship Program (summer 2026). The question was simple: when you reconstruct the path of a charged particle from noisy detector hits, does a neural network actually do better than a Kalman filter?

The setup is a particle moving in a circle in a uniform magnetic field. The detector records its position at every time step with Gaussian noise (σ = 0.05), and sometimes misses a hit. I compare three ways of recovering the true path:

- A linear Kalman filter that assumes straight-line motion (KF-CV). This model is wrong on purpose, so I can measure how much a bad model costs.
- An Extended Kalman filter (EKF) that knows the motion is circular but has to estimate the curvature ω, which is the particle's momentum, from the data.
- An LSTM trained on simulated tracks. Like the filters, it only sees past hits, and it is told when a hit is missing.

![The three methods on the same noisy track](figures/lstm_step5.png)

## Results

Mean position error over 200 noisy versions of the same track, ignoring the first 50 steps:

- raw hits: 0.0627
- KF-CV: 0.0216
- EKF: 0.0096
- KF given the true ω (a control, not a real method): 0.0072

The EKF is about 2.3 times more accurate than the straight-line filter, and having to estimate ω only costs it a factor of 1.33 compared with being given the answer. Starting from a wrong guess (ω = 0.5 instead of 1.0), it still converges to within about 0.002 of the true value.

One thing that surprised me: the process noise you would choose from the physics (σₐ = vω) was about 5 times too small. The curvature isn't random noise. It's a systematic error that builds up step after step, so the filter needs much more slack than the textbook value suggests.

### Missing hits

Next I removed a block of 100 consecutive hits at different points along the track.

![Error at the end of the track depending on where the gap was](figures/gap_placement.png)

Where the gap happened mattered more than I expected. An early gap tripled the EKF's error at the end of the track (0.006 to 0.019), because those early hits are what it uses to pin down ω. The straight-line filter and the LSTM barely noticed. While the hits are completely gone, though, the order flips: the EKF keeps following the circle (error 0.009), the straight-line filter drifts off (0.247) and the LSTM loses the track (0.423).

There is also a multi-particle part, where hits are lost when two particles pass through the same detector cell (`multi_particle.py` and the `occupancy_*` files).

## Running it

You need Python 3.10 or newer.

```bash
git clone https://github.com/adam-haidar/kalman-vs-lstm-tracking.git
cd kalman-vs-lstm-tracking
pip install -e ".[dev]"
```

The LSTM experiments also need PyTorch: `pip install -e ".[dev,lstm]"`.

Each experiment runs as a module, prints its results and saves a figure in the current folder:

- `python -m tracking.kalman_filter` for the straight-line filter against raw hits
- `python -m tracking.ekf` for the straight-line filter against the EKF
- `python -m tracking.lstm_model` for all three methods (needs PyTorch)
- `python -m tracking.gap_placement` for the missing-hit experiment (needs PyTorch)

To run the tests, use `pytest`. They check the physics of the simulator, that each filter beats the raw hits, the EKF's Jacobian against a numerical one, and the occupancy model.

## Limitations

- Everything is simulated, in 2D, with a uniform field and Gaussian noise.
- I assume we already know which hits belong to which track, so there is no hit-to-track association.
- The headline numbers come from one operating point (σ = 0.05, time step 0.01).

## Credits

Mentored by Matthew Hankins (University of Maryland) through Sci-MI.

MIT license, see [LICENSE](LICENSE).
