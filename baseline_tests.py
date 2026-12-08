"""
Baseline robustness tests for the cascaded attitude controller.
Test the baseline case, and change individual parameters with different tests (augmented baseline).
"""
import numpy as np
import config as cfg

from dynamics import rk4
from metrics import compute_metrics
from lqr_controller import lqr_gains, LQRController
from controller import cascaded_attitude_controller
from reaction_wheels import addAlignmentErrors, update_reaction_wheels
from math_functions import euler_to_quat, quat_mult, quat_conj, quat_norm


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
