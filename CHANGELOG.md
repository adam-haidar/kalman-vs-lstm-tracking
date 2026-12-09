# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-09

### Added

- Simulator for a charged particle in a uniform magnetic field, with Gaussian measurement noise.
- Linear constant-velocity Kalman filter (KF-CV) with missing-hit support.
- Extended Kalman filter estimating the curvature omega, and a known-omega control (KF-rot).
- Causal LSTM baseline with a hit-validity input channel.
- Experiments on missing-data gap placement and multi-particle detector occupancy.
- Installable `tracking` package, unit tests, linting and continuous integration.
