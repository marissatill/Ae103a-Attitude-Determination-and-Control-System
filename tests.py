import numpy as np
import config as cfg

from math_functions import quat_norm
from lqr_controller import lqr_gains, LQRController
from kalman_filter import KalmanLQRController, SIGMA_THETA, SIGMA_OMEGA
from baseline_tests import TESTS, run_test, many_runs, baseline_controller, lqr_controller
from metrics import print_metrics_table, plot_results, plot_per_axis, print_mutiple_runs_summary, plot_estimate


# Baseline controller tests
def baseline_testing():
    table, all_runs = [], []
    for test in TESTS:
        hist, m, p = run_test(test)
        table.append((test["name"], m))
        all_runs.append((test["name"], hist, p))

    print_metrics_table(table)
    plot_results(all_runs, "results_baseline")
    plot_per_axis(all_runs, "results_baseline")

    metrics_states, _ = many_runs()
    print_mutiple_runs_summary(metrics_states)


# Test best lqr inner loop value
def inner_loop_test(Q, R, angles_deg=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50]):
    scenario = dict(disturbance=np.array([1e-3, 0, 0]), I_true=cfg.I @ np.diag([1.25, 0.75, 1.0]))  # same for every run
    tests = [dict(name="Baseline", **scenario)]
    for angle in angles_deg:
        tests.append(dict(name=f"LQR_{angle}", controller=lqr_controller(Q, R, angle), **scenario))

    table, all_runs = [], []
    for test in tests:
        hist, m, p = run_test(test)
        table.append((test["name"], m))
        all_runs.append((test["name"], hist, p))

    print_metrics_table(table)
    plot_per_axis(all_runs, "results_inner_loop_q2")


# Test for best lqr Q and R values
def lqr_q_r_test():
    Q = [np.diag([qi, qt, qw])
     for qi in [100, 150, 200]
     for qt in [200, 250, 300, 350]
     for qw in [25, 30, 35]]
    R = [1e5]
    
    # Baseline on the multiple runs test
    baseline, _ = many_runs(controller=baseline_controller)
    print("\nBASELINE")
    print_mutiple_runs_summary(baseline)

    keys = ["settle_time_s", "overshoot_pct", "ss_error_deg", "effort_mNms", "rpm_frac", "tau_sat_pct"]
    results = []  # one entry per Q/R design

    for q in Q:
        for r in R:
            metrics, _ = many_runs(controller=lqr_controller(q, np.array([[r]]), 20))

            # Checks
            problems = []
            n_never = sum(m["settle_time_s"] is None for m in metrics)
            if n_never > 0:
                problems.append(f"VIOLATION {n_never} never settled")
            if max(m["rpm_frac"] for m in metrics) >= 1:
                problems.append("VIOLATION wheel speed limit")
            A, B, K, S, E = lqr_gains(q, np.array([[r]]))
            if np.abs(E).max() > 6.3:  # 10 Hz controller: keep poles 10x below the sample rate (2*pi*10/10)
                problems.append(f"VIOLATION pole {np.abs(E).max():.1f} rad/s")
            for key in keys:
                lqr_worst = max(m[key] for m in metrics if m[key] is not None)
                base_worst = max(m[key] for m in baseline if m[key] is not None)
                if lqr_worst > base_worst:
                    problems.append(f"{key} worse")

            settle = [m["settle_time_s"] for m in metrics if m["settle_time_s"] is not None]
            results.append(dict(Q=np.diag(q), R=r, problems=problems,
                                settle=max(settle) if settle else np.inf,
                                os=max(m["overshoot_pct"] for m in metrics),
                                ss_mean=np.mean([m["ss_error_deg"] for m in metrics])))

    # Summary: fewest problems is the best case, followed by fastest worst-case settling
    results.sort(key=lambda x: (len(x["problems"]), x["settle"]))
    print(f"\n{'Q diag':<22}{'R':>8}{'worst settle[s]':>17}{'worst OS[%]':>13}{'mean ss_err[deg]':>18}   problems")
    for res in results:
        print(f"{str(res['Q']):<22}{res['R']:>8.0e}{res['settle']:>17.1f}{res['os']:>13.1f}{res['ss_mean']:>18.2e}   "
              + (", ".join(res["problems"]) if res["problems"] else "none"))


# Compare controllers
def compare_controllers(Q = np.diag([200, 350, 30]), R=np.array([[1e5]]), int_limit=15):
    TESTS = [
    dict(name="Default"),
    dict(name="Default LQR", controller=lqr_controller(Q, R, int_limit)),
    dict(name="Disturbance 1000 uNm", disturbance=np.array([1e-3, 0, 0])),
    dict(name="Disturbance 1000 uNm LQR", disturbance=np.array([1e-3, 0, 0]), controller=lqr_controller(Q, R, int_limit)),

    dict(name="Inertia +25%", I_true=1.25 * cfg.I),
    dict(name="Inertia +25% LQR", I_true=1.25 * cfg.I, controller=lqr_controller(Q, R, int_limit)),
    dict(name="Inertia asymmetric", I_true=cfg.I @ np.diag([1.25, 0.75, 1.0])),
    dict(name="Inertia asymmetric LQR", I_true=cfg.I @ np.diag([1.25, 0.75, 1.0]), controller=lqr_controller(Q, R, int_limit)),

    dict(name="Initially rotated", q0=quat_norm(np.array([0.25, -0.25, -0.25, 0.25]))),
    dict(name="Initially rotated LQR", q0=quat_norm(np.array([0.25, -0.25, -0.25, 0.25])), controller=lqr_controller(Q, R, int_limit)),

    dict(name="Initially rotating", w0=np.array([-np.deg2rad(10), np.deg2rad(10), np.deg2rad(10)])),
    dict(name="Initially rotating LQR", w0=np.array([-np.deg2rad(10), np.deg2rad(10), np.deg2rad(10)]), controller=lqr_controller(Q, R, int_limit)),

    dict(name="New Final Target", euler_desired_deg=np.array([50.0, -20, 10])),
    dict(name="New Final Target LQR", euler_desired_deg=np.array([50.0, -20, 10]), controller=lqr_controller(Q, R, int_limit)),
    ]

    table, all_runs = [], []

    for test in TESTS:
        hist, m, p = run_test(test)
        table.append((test["name"], m))
        all_runs.append((test["name"], hist, p))

    print_metrics_table(table)
    plot_results(all_runs, "results_controller_comparison")
    plot_per_axis(all_runs, "results_controller_comparison")

    metrics_states, _ = many_runs(controller=lqr_controller(Q, R, int_limit))
    print_mutiple_runs_summary(metrics_states)


# Sensor noise + Kalman filter test
def kalman_test(Q=np.diag([200, 350, 30]), R=np.array([[1e5]]), int_limit=15):
    A, B, K, S, E = lqr_gains(Q, R)

    # Noise covariances
    Rn = np.array([[SIGMA_THETA**2 * cfg.DT]])
    Qn = np.array([[100 * SIGMA_OMEGA**2 * cfg.DT]])
    kf = KalmanLQRController(K, int_limit, Qn, Rn)
    print("Kalman gain L =", kf.L_k)
    print("Estimator pole =", kf.E)

    controllers = {"Perfect state": LQRController(K, int_limit),
                   "Noisy, no filter": KalmanLQRController(K, int_limit, Qn, Rn, use_filter=False),
                   "Kalman filter": kf}

    # Individual tests
    table = []
    for name, ctrl in controllers.items():
        for test in TESTS:
            hist, m, p = run_test({**test, "controller": ctrl})
            table.append((f"{test['name']} | {name}", m))
    print_metrics_table(table)

    # Many runs
    for name, ctrl in controllers.items():
        print("\n" + name)
        metrics, _ = many_runs(controller=ctrl)
        print_mutiple_runs_summary(metrics)

    # Actual vs estimate plot for the default case
    hist, m, p = run_test(dict(controller=kf))
    plot_estimate(kf, hist["t"])


if __name__ == "__main__":
    # baseline_testing()
    # lqr_q_r_test()
    # inner_loop_test(np.diag([200, 350, 30]), np.array([[1e5]]))
    # compare_controllers()
    kalman_test()
