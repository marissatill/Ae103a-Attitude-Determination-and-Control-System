"""Performance metrics for attitude control simulations. Built for baseline_tests.py."""
import numpy as np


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
