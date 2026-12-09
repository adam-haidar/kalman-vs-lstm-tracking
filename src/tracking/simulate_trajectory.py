"""Charged particle in a uniform magnetic field, with Gaussian detector noise."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def generate_true_trajectory(q, m, Bz, x0, y0, vx0, vy0, dt, n_steps):
    """Exact circular motion of a charge q, mass m in field Bz, sampled every dt."""
    omega = q * Bz / m

    px = np.zeros(n_steps + 1)
    py = np.zeros(n_steps + 1)
    vx = np.zeros(n_steps + 1)
    vy = np.zeros(n_steps + 1)

    px[0], py[0], vx[0], vy[0] = x0, y0, vx0, vy0

    cos_wt = np.cos(omega * dt)
    sin_wt = np.sin(omega * dt)

    for i in range(n_steps):
        vx[i + 1] = vx[i] * cos_wt + vy[i] * sin_wt
        vy[i + 1] = vy[i] * cos_wt - vx[i] * sin_wt

        px[i + 1] = px[i] + (vx[i] * sin_wt - vy[i] * (cos_wt - 1)) / omega
        py[i + 1] = py[i] + (vy[i] * sin_wt + vx[i] * (cos_wt - 1)) / omega

    return px, py, vx, vy


def add_measurement_noise(px, py, sigma, seed=None):
    """Add independent Gaussian noise of standard deviation sigma to each position."""
    rng = np.random.default_rng(seed)
    noise_x = rng.normal(0.0, sigma, size=px.shape)
    noise_y = rng.normal(0.0, sigma, size=py.shape)
    return px + noise_x, py + noise_y


if __name__ == "__main__":

    q = 1.0
    m = 1.0
    Bz = 1.0
    omega = q * Bz / m

    dt = 0.01
    T_total = 2 * np.pi / omega
    n_steps = int(T_total / dt)

    x0, y0 = 0.0, 0.0
    vx0, vy0 = 1.0, 0.0

    px, py, vx, vy = generate_true_trajectory(
        q, m, Bz, x0, y0, vx0, vy0, dt, n_steps)

    radius_est = 0.5 * (px.max() - px.min())

    print(f"omega = {omega}")
    print(f"dt = {dt}, n_steps = {n_steps}")
    print(
        f"estimated radius from path extent = {radius_est:.4f} (expected 1.0)")
    print(
        f"py[1] = {py[1]:.6f} (should be negative: clockwise for q,m,Bz > 0)")

    sigma = 0.05
    seed = 42
    meas_x, meas_y = add_measurement_noise(px, py, sigma, seed=seed)
    print(f"sigma = {sigma}, seed = {seed}")

    plt.figure(figsize=(6, 6))
    plt.plot(px, py, linewidth=1.5, color="tab:blue", label="true path")
    plt.scatter(meas_x, meas_y, s=4, color="tab:orange",
                alpha=0.5, label="noisy measurements")
    plt.scatter([px[0]], [py[0]], color="green", zorder=5, label="start")
    plt.gca().set_aspect("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"True path vs. noisy measurements (sigma={sigma})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("true_trajectory.png", dpi=150)
    print("Saved true_trajectory.png")
