import numpy as np
import pytest

from tracking.ekf import (
    f_augmented,
    jacobian_augmented,
    jacobian_numerical,
    run_ekf_augmented,
)
from tracking.kalman_filter import (
    BURN_IN,
    DT,
    OMEGA,
    SIGMA,
    SIGMA_A,
    SPEED,
    make_truth,
    mean_position_error,
    run_kalman_filter,
    single_trial,
)
from tracking.multi_particle import apply_occupancy, generate_particles
from tracking.simulate_trajectory import add_measurement_noise, generate_true_trajectory


def test_speed_is_conserved():
    _, _, vx, vy = generate_true_trajectory(1.0, 1.0, 1.0, 0, 0, 1, 0, 0.01, 628)
    speed = np.hypot(vx, vy)
    assert np.max(np.abs(speed - 1.0)) < 1e-12


def test_radius_matches_physics():
    px, _, _, _ = generate_true_trajectory(1.0, 1.0, 2.0, 0, 0, 1, 0, 0.01, 400)
    radius = 0.5 * (px.max() - px.min())
    assert radius == pytest.approx(1.0 / 2.0, abs=1e-3)


def test_noise_is_reproducible_with_seed():
    px, py, _, _ = make_truth()
    a = add_measurement_noise(px, py, SIGMA, seed=1)
    b = add_measurement_noise(px, py, SIGMA, seed=1)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_kf_beats_raw_measurements():
    result = single_trial(seed=0)
    assert result["kf_err"] < result["raw_err"]


def test_kf_handles_missing_hits():
    px, py, _, _ = make_truth()
    mx, my = add_measurement_noise(px, py, SIGMA, seed=3)
    rng = np.random.default_rng(3)
    valid = rng.random(len(mx)) > 0.2
    valid[:2] = True
    ex, ey, _ = run_kalman_filter(mx, my, DT, SIGMA, SIGMA_A,
                                  omega=OMEGA, speed=SPEED, valid=valid)
    kf = mean_position_error(ex, ey, px, py, burn_in=BURN_IN)
    raw = mean_position_error(mx, my, px, py, burn_in=BURN_IN)
    assert kf < raw


def test_kf_rejects_missing_first_hits():
    px, py, _, _ = make_truth()
    valid = np.ones(len(px), dtype=bool)
    valid[1] = False
    with pytest.raises(ValueError):
        run_kalman_filter(px, py, DT, SIGMA, SIGMA_A, valid=valid)


@pytest.mark.parametrize("omega", [1.0, -1.5, 1e-6, 0.03])
def test_jacobian_matches_numerical(omega):
    x = np.array([0.3, -0.2, 0.8, 0.4, omega])
    J_analytic = jacobian_augmented(x, DT)
    J_numeric = jacobian_numerical(f_augmented, x, DT)
    assert np.max(np.abs(J_analytic - J_numeric)) < 1e-6


def test_ekf_positive_control():
    px, py, _, _ = make_truth()
    ex, ey, _, _, _ = run_ekf_augmented(px.copy(), py.copy(), DT, 0.0,
                                        0.0, 0.0, OMEGA, 1e-12)
    assert mean_position_error(ex, ey, px, py, burn_in=BURN_IN) < 1e-6


def test_ekf_recovers_omega_from_wrong_prior():
    px, py, _, _ = make_truth()
    mx, my = add_measurement_noise(px, py, SIGMA, seed=11)
    _, _, w_est, _, _ = run_ekf_augmented(mx, my, DT, SIGMA, 0.0, 0.0, 0.5, 1.0)
    assert w_est[-1] == pytest.approx(OMEGA, abs=0.01)


def test_ekf_beats_constant_velocity_kf():
    px, py, _, _ = make_truth()
    mx, my = add_measurement_noise(px, py, SIGMA, seed=5)
    a, b, _ = run_kalman_filter(mx, my, DT, SIGMA, SIGMA_A,
                                omega=OMEGA, speed=SPEED)
    c, d, _, _, _ = run_ekf_augmented(mx, my, DT, SIGMA, 0.0, 0.0, 0.5, 1.0)
    kf = mean_position_error(a, b, px, py, burn_in=BURN_IN)
    ekf = mean_position_error(c, d, px, py, burn_in=BURN_IN)
    assert ekf < kf


def test_zero_cell_size_drops_nothing():
    rng = np.random.default_rng(0)
    truths, _, _ = generate_particles(n_particles=4, rng=rng)
    valid = apply_occupancy(truths, 0.0, rng)
    assert valid.all()


def test_occupancy_protects_first_two_steps():
    rng = np.random.default_rng(0)
    truths, _, _ = generate_particles(n_particles=8, rng=rng)
    valid = apply_occupancy(truths, 0.5, rng)
    assert valid[:, :2].all()
    assert not valid.all()


def test_lstm_output_shape():
    torch = pytest.importorskip("torch")
    from tracking.lstm_model import TrackLSTM

    model = TrackLSTM(hidden=16)
    out = model(torch.zeros(4, 100, 3))
    assert out.shape == (4, 100, 2)
