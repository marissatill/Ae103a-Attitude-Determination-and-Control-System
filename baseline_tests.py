"""
Baseline robustness tests for the cascaded attitude controller.
Test the baseline case, and change individual parameters with different tests (augmented baseline).
"""
import os
import numpy as np
import config as cfg
import matplotlib.pyplot as plt

from dynamics import rk4
from lqr_controller import lqr_gains, LQRController
from controller import cascaded_attitude_controller
from metrics import compute_metrics, error_angle_deg
from reaction_wheels import addAlignmentErrors, update_reaction_wheels
from math_functions import euler_to_quat, quat_mult, quat_conj, quat_norm


SHOW_PLOTS = False
OMEGA_MAX = 2.0  # body rate command limit [rad/s] (same value main.py)
RUNS = 150  # number of different cases to test
SEED = 42

# Controller wrappers
def baseline_controller(q_err_vec, omega, I_ctrl):
    return cascaded_attitude_controller(q_err_vec, omega, I_ctrl,
                                        Ts=cfg.T_SETTLE, zeta=cfg.ZETA,
                                        omega_max=OMEGA_MAX, torque_max=None)

def lqr_controller(Q, R, int_limit):
    A, B, K, S, E = lqr_gains(Q, R)
    return LQRController(K, int_limit)

# Default scenario
DEFAULTS = dict(
    controller=baseline_controller,
    T_total=20.0,                    # simulation length [s]
    I_true=cfg.I,                    # inertia of the spacecraft
    I_ctrl=cfg.I,                    # inertia the controller sees
    disturbance=np.zeros(3),         # constant external torque, body frame [N m]
    tau_max=cfg.TAU_MAX,             # wheel torque limit
    J_rw=cfg.J_RW,                   # wheel rotor inertia
    w_rw_max=cfg.W_RW_MAX,           # wheel speed limit
    q0=np.array([1.0, 0, 0, 0]),     # initial attitude
    w0=np.zeros(3),                  # initial body rate [rad/s] (nonzero = rotating)
    euler_desired_deg=(20, 90, 60),  # target (roll, pitch, yaw) [deg]
    misalign=True,                   # use 10 deg misaligned wheel axes
    failure=True,                    # simulated RW1 failure
)

# Test cases
TESTS = [
    dict(name="Default"),

    # Constant external disturbance torque
    dict(name="Disturbance 1 uNm", disturbance=np.array([1e-6, 0, 0])),
    dict(name="Disturbance 10 uNm", disturbance=np.array([1e-5, 0, 0])),
    dict(name="Disturbance 1000 uNm", disturbance=np.array([1e-3, 0, 0])),

    # Inertia changes
    dict(name="Inertia +25%", I_true=1.25 * cfg.I),
    dict(name="Inertia asymmetric", I_true=cfg.I @ np.diag([1.25, 0.75, 1.0])),

    # Initially different attitude
    dict(name="Initially rotated", q0=quat_norm(np.array([0.25, -0.25, -0.25, 0.25]))),  # New random initial attitude

    # Initially rotating
    dict(name="Initially rotating", w0=np.array([-np.deg2rad(10), np.deg2rad(10), np.deg2rad(10)])),  # All axis by 10º/s

    # New final target
    dict(name="New Final Target", euler_desired_deg=np.array([50.0, -20, 10])),  # New random final target
]

# Simulation (per test) (like main.py)
def simulate(params):  # Params are all parameters in the augmented default test
    RW_axis = cfg.RW_AXES.T
    RW_axis_pinv = np.linalg.pinv(RW_axis)
    RW_axis_with_err = addAlignmentErrors(cfg.RW_AXES).T if params["misalign"] else RW_axis
    I_true = params["I_true"]
    I_true_inv = np.linalg.inv(I_true)

    # Clear controller memory
    if hasattr(params["controller"], "reset"):
        params["controller"].reset()

    # Simulation parameters
    N = int(params["T_total"] / cfg.DT)
    t = np.arange(N) * cfg.DT

    # Initialize state
    state = np.zeros(7)
    state[:4] = quat_norm(params["q0"])  # initial quaternion
    state[4:] = params["w0"]             # initial body rate
    w_rw = np.zeros(4)

    # Desired attitude quaternion
    roll_d, pitch_d, yaw_d = np.deg2rad(params["euler_desired_deg"])
    qd_cmd = euler_to_quat(roll_d, pitch_d, yaw_d)
    qd_cmd = qd_cmd / np.linalg.norm(qd_cmd)

    # History arrays
    failure_hist = []
    state_hist = []
    qd_hist = []
    wd_hist = []
    w_rw_hist = []
    tau_rw_hist = []
    q_err_hist = []

    # Simulation loop
    for k in range(N):
        t_now = t[k]

        # Set desired state
        if t[k] < cfg.T_COMMAND:
            qd, wd = quat_norm(params["q0"]), np.zeros(3)
        else:
            qd, wd = qd_cmd, np.zeros(3)

        # Extract current state
        q, w = state[:4], state[4:]
        q_err = quat_mult(quat_conj(qd), q)
        if q_err[0] < 0:
            q_err = -q_err
        q_err_hist.append(q_err.copy())

        # Compute control torque (controller chosen by the test)
        torque_cmd, wd = params["controller"](q_err[1:], w, params["I_ctrl"])

        # Map to wheel torques
        tau_rw_cmd = np.clip(RW_axis_pinv @ torque_cmd, -params["tau_max"], params["tau_max"])

        # Check for failure
        failure = params["failure"] and (t_now >= cfg.T_FAILURE) and (t_now <= (cfg.T_FAILURE + cfg.FAILURE_DURATION))

        # Update reaction wheels
        w_rw, tau_rw_actual = update_reaction_wheels(
            w_rw, tau_rw_cmd, params["J_rw"], params["w_rw_max"], cfg.DT, failure
        )

        # Integrate spacecraft dynamics
        state = rk4(state, RW_axis_with_err @ tau_rw_actual + params["disturbance"], cfg.DT, I_true_inv, I_true)
        state[:4] = quat_norm(state[:4])

        # Store history
        failure_hist.append(failure)
        state_hist.append(state.copy())
        qd_hist.append(qd.copy())
        wd_hist.append(wd.copy())
        w_rw_hist.append(w_rw.copy())
        tau_rw_hist.append(tau_rw_actual.copy())

    # Convert to arrays
    failure_hist = np.array(failure_hist)
    state_hist = np.array(state_hist)
    qd_hist = np.array(qd_hist)
    wd_hist = np.array(wd_hist)
    w_rw_hist = np.array(w_rw_hist)
    tau_rw_hist = np.array(tau_rw_hist)
    q_err_hist = np.array(q_err_hist)

    # Return everything (main.py animates here instead)
    return dict(t=t, state=state_hist, qd=qd_hist, failure=failure_hist,
                q_err=q_err_hist, w=state_hist[:, 4:], w_cmd=wd_hist,
                tau_rw=tau_rw_hist, w_rw=w_rw_hist)

# Wrapper
def run_test(test):
    params = {**DEFAULTS, **test}  # Merge a test's params into DEFAULTS
    hist = simulate(params)
    m = compute_metrics(hist["t"], hist["q_err"], hist["tau_rw"], hist["w_rw"],
                        cfg.T_COMMAND, params["w_rw_max"],
                        hist["w"], hist["w_cmd"], OMEGA_MAX, params["tau_max"])
    return hist, m, params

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

    ax_rw.axhline(DEFAULTS["w_rw_max"], color='k', ls='--')
    ax_rw.axhline(-DEFAULTS["w_rw_max"], color='k', ls='--')
    ax_tau.axhline(DEFAULTS["tau_max"], color='k', ls='--')
    ax_tau.axhline(-DEFAULTS["tau_max"], color='k', ls='--')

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

    if SHOW_PLOTS:
        plt.show()

# Test multiple random runs with all different random parameters
def many_runs(n_runs=RUNS, seed=SEED, controller=None):
    rng = np.random.default_rng(seed)
    metrics, hists = [], []
    for k in range(n_runs):
        q0 = quat_norm(rng.normal(size=4))  # uniformly random attitude
        w0 = rng.uniform(-np.deg2rad(10), np.deg2rad(10), size=3)  # randomized initial angular velocity (~10º/s max along any axis)
        euler_desired_deg = np.array([
            rng.uniform(-180, 180),
            rng.uniform(-90, 90),  # Pitch isn't redundant (past singularity)
            rng.uniform(-180, 180),
        ])
        disturbance = rng.uniform(-1e-4, 1e-4, size=3)  # kept inside the settling range
        I_true = cfg.I @ np.diag(rng.uniform(0.75, 1.25, size=3))
        test = dict(name=f"Run {k}", q0=q0, w0=w0, euler_desired_deg=euler_desired_deg, disturbance=disturbance, I_true=I_true)
        if controller is not None:
            test["controller"] = controller
        hist, m, params = run_test(test)
        metrics.append(m)
        hists.append(hist)
    return metrics, hists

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
