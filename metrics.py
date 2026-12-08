"""Performance metrics for attitude control simulations. Built for baseline_tests.py."""
import os
import numpy as np
import config as cfg
import matplotlib.pyplot as plt


def error_angle_deg(q_err):
    """Total attitude error angle from an error quaternion"""
    q_err = np.atleast_2d(q_err)
    vec_norm = np.linalg.norm(q_err[:, 1:], axis=1)
    return np.rad2deg(2 * np.arctan2(vec_norm, np.abs(q_err[:, 0])))


def compute_metrics(t, q_err_hist, tau_rw_hist, w_rw_hist, t_cmd, w_rw_max,
                    w_hist, w_cmd_hist, omega_max, tau_max,
                    tol_deg=2.0, ss_window=2.0, verbose=False):
    """Compute standard performance metrics for one simulation run."""
    dt = t[1] - t[0]
    k0 = np.searchsorted(t, t_cmd)  # first index at/after the command
    err = error_angle_deg(q_err_hist)

    # Settling time (last time the error was outside the tol_deg settling band (2º))
    outside = np.where(err[k0:] > tol_deg)[0]
    if len(outside) == 0:
        settle = 0.0
    elif outside[-1] + k0 == len(t) - 1:  # At or outside of total simulation time
        settle = None
    else:
        settle = t[k0 + outside[-1] + 1] - t_cmd

    # Overshoot (signed angle about the initial error)
    axis = q_err_hist[k0, 1:] / np.linalg.norm(q_err_hist[k0, 1:])
    signed = np.rad2deg(2 * np.arctan2(q_err_hist[k0:, 1:] @ axis, q_err_hist[k0:, 0]))
    overshoot = max(0.0, -signed.min()) / signed[0] * 100

    # Steady-state error (average over the final ss_window)
    ss = err[t >= t[-1] - ss_window].mean()

    m = dict(
        settle_time_s=settle,
        overshoot_pct=overshoot,
        ss_error_deg=ss,
        peak_tau_mNm=np.abs(tau_rw_hist).max() * 1e3,
        effort_mNms=np.abs(tau_rw_hist).sum() * dt * 1e3,
        peak_rpm=np.abs(w_rw_hist).max() * 60 / (2 * np.pi),
        rpm_frac=np.abs(w_rw_hist).max() / w_rw_max,  # Reaction wheel speed limit
        peak_rate_degs=np.rad2deg(np.linalg.norm(w_hist, axis=1).max()),  # Fastest body rotation
        rate_cmd_frac=np.linalg.norm(w_cmd_hist, axis=1).max() / omega_max,  # >= 1.0 means angular rate limit was hit (outer loop)
        tau_sat_pct=100 * np.mean(np.abs(tau_rw_hist).max(axis=1) >= 0.999 * tau_max),  # Torque limit check
    )
    if verbose:
        print_metrics_table(m)
    return m


def print_metrics_table(results):
    """Print a table. results = list of (name, metrics_dict)."""
    cols = [("settle_time_s", "settle[s]", "{:9.2f}"),
            ("overshoot_pct", "OS[%]", "{:7.2f}"),
            ("ss_error_deg", "ss_err[deg]", "{:11.2e}"),
            ("peak_tau_mNm", "tau_pk[mNm]", "{:11.3f}"),
            ("effort_mNms", "effort[mNms]", "{:12.2f}"),
            ("peak_rpm", "rpm_pk", "{:8.0f}"),
            ("rpm_frac", "rpm/max", "{:7.2f}"),
            ("peak_rate_degs", "rate_pk[deg/s]", "{:14.1f}"),
            ("rate_cmd_frac", "w_cmd/max", "{:9.2f}"),
            ("tau_sat_pct", "tau_sat[%]", "{:10.1f}")]
    width = max(len(n) for n, _ in results) + 2
    header = "".join(f"{h:>{len(fmt.format(0))}} " for _, h, fmt in cols)
    print(f"{'test':<{width}}" + header)
    print("-" * (width + len(header)))
    for name, m in results:
        row = ""
        for key, _, fmt in cols:
            v = m[key]
            row += (f"{'never':>{len(fmt.format(0))}}" if v is None else fmt.format(v)) + " "
        print(f"{name:<{width}}" + row)


# Plotting
def plot_results(all_runs, plot_dir="results"):
    # Same 4 telemetry plots as main.py (no 3D CubeSat), all tests overlaid
    # Color = test case, line style = axis / wheel number
    os.makedirs(plot_dir, exist_ok=True)
    fig, ((ax_err, ax_w), (ax_rw, ax_tau)) = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    styles = ['-', '--', ':', '-.']

    for i, (name, hist, params) in enumerate(all_runs):
        color = f"C{i}"
        t = hist["t"]

        # Pointing error, log scale
        err = error_angle_deg(hist["q_err"])
        ax_err.semilogy(t, np.maximum(err, 1e-6), color=color, label=name)

        # Angular rates (wx, wy, wz)
        for j in range(3):
            ax_w.plot(t, hist["w"][:, j], color=color, ls=styles[j])

        # Reaction wheel speeds and torques (RW1-RW4)
        for j in range(4):
            ax_rw.plot(t, hist["w_rw"][:, j], color=color, ls=styles[j])
            ax_tau.plot(t, hist["tau_rw"][:, j], color=color, ls=styles[j])

    for j, label in enumerate(['wx', 'wy', 'wz']):
        ax_w.plot([], [], color='k', ls=styles[j], label=label)
    for j in range(4):
        ax_rw.plot([], [], color='k', ls=styles[j], label=f'RW{j+1}')
        ax_tau.plot([], [], color='k', ls=styles[j], label=f'RW{j+1}')

    ax_rw.axhline(cfg.W_RW_MAX, color='k', ls='--')
    ax_rw.axhline(-cfg.W_RW_MAX, color='k', ls='--')
    ax_tau.axhline(cfg.TAU_MAX, color='k', ls='--')
    ax_tau.axhline(-cfg.TAU_MAX, color='k', ls='--')

    ax_err.axhline(2.0, color='k', ls=':', label="2 deg band")
    ax_err.set_title("Pointing Error")
    ax_err.set_ylabel("deg")
    ax_w.set_title("Angular Rates")
    ax_w.set_ylabel("rad/s")
    ax_rw.set_title("Reaction Wheel Speeds")
    ax_rw.set_ylim([-120, 120])
    ax_rw.set_ylabel("rad/s")
    ax_tau.set_title("Reaction Wheel Torques")
    ax_tau.set_ylabel("N.m")
    for ax in (ax_err, ax_w, ax_rw, ax_tau):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    ax_rw.set_xlabel("time [s]")
    ax_tau.set_xlabel("time [s]")

    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "baseline_telemetry"), dpi=200)


# Per-axis pointing error
def plot_per_axis(all_runs, plot_dir="results"):
    os.makedirs(plot_dir, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for i, (name, hist, params) in enumerate(all_runs):
        theta_deg = np.rad2deg(2 * hist["q_err"][:, 1:])   # small-angle error per axis [deg]
        for j in range(3):
            axes[j].plot(hist["t"], theta_deg[:, j], color=f"C{i}", label=name)
    for j, axis_name in enumerate(["x (roll)", "y (pitch)", "z (yaw)"]):
        axes[j].axhline(0, color='k', lw=0.8)
        axes[j].set_ylim([-10, 10])
        axes[j].set_ylabel(f"{axis_name} error [deg]")
        axes[j].grid(alpha=0.3)
    axes[0].set_title("Pointing Error per Axis")
    axes[0].legend(loc='upper right')
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "baseline_axis_error"), dpi=200)


# Metrics table for multiple runs
def print_mutiple_runs_summary(metrics):
    settle = [m["settle_time_s"] for m in metrics if m["settle_time_s"] is not None]
    n_never = len(metrics) - len(settle)
    rows = [("settle[s]", settle),
            ("OS[%]", [m["overshoot_pct"] for m in metrics]),
            ("ss_err[deg]", [m["ss_error_deg"] for m in metrics]),
            ("effort[mNms]", [m["effort_mNms"] for m in metrics]),
            ("rpm/max", [m["rpm_frac"] for m in metrics]),
            ("w_cmd/max", [m["rate_cmd_frac"] for m in metrics]),
            ("tau_sat[%]", [m["tau_sat_pct"] for m in metrics])]
    print(f"\nTests: {len(metrics)} runs, {n_never} never settled")
    print(f"{'metric':<14}{'mean':>10}{'std':>10}{'worst':>10}")
    print("-" * 44)
    for label, vals in rows:
        vals = np.array(vals)
        print(f"{label:<14}{vals.mean():>10.3g}{vals.std():>10.3g}{vals.max():>10.3g}")


def plot_estimate(ctrl, t, plot_dir="results_kalman", t_start=5.0):
    # Actual vs measured vs estimated attitude error per axis
    os.makedirs(plot_dir, exist_ok=True)
    true = np.rad2deg(np.array(ctrl.hist["true"]))
    meas = np.rad2deg(np.array(ctrl.hist["meas"]))
    est  = np.rad2deg(np.array(ctrl.hist["est"]))
    k0 = np.searchsorted(t, t_start)  # Time to start plot at

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for j, axis_name in enumerate(["x (roll)", "y (pitch)", "z (yaw)"]):
        axes[j].plot(t[k0:], meas[k0:, j], color="lightgrey", label="Measured (noisy)")
        axes[j].plot(t[k0:], true[k0:, j], color="C0", label="Actual")
        axes[j].plot(t[k0:], est[k0:, j], color="C1", label="Kalman estimate")
        axes[j].set_ylabel(f"{axis_name} [deg]")
        axes[j].grid(alpha=0.3)
    axes[0].set_title("Attitude Error: Actual vs. Kalman Estimate")
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "kalman_estimate_close"), dpi=200)
