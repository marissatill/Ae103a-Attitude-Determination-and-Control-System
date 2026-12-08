"""
Demo: compare the baseline, LQR, and LQR + Kalman filter controllers,
then show the original animation (main.py) with the final controller.

Run:  python3 demo.py
"""
import os
import numpy as np
import config as cfg

from metrics import print_metrics_table
from matplotlib.animation import FuncAnimation
from lqr_controller import lqr_gains, LQRController
from metrics import print_mutiple_runs_summary
from baseline_tests import TESTS, run_test, many_runs, baseline_controller
from kalman_filter import KalmanLQRController, SIGMA_THETA, SIGMA_OMEGA
from plot_functions import setup_figure, create_animation_update_function

# Final design
Q = np.diag([200, 350, 30])
R = np.array([[1e5]])
INT_LIMIT = 15  # inner stage angle [deg]

A, B, K, S, E = lqr_gains(Q, R)
Rn = np.array([[SIGMA_THETA**2 * cfg.DT]])
Qn = np.array([[100 * SIGMA_OMEGA**2 * cfg.DT]])

controllers = {"Baseline": baseline_controller,
               "LQR": LQRController(K, INT_LIMIT),
               "LQR + Kalman": KalmanLQRController(K, INT_LIMIT, Qn, Rn)}

# Individual test cases
table = []
for test in TESTS:
    for name, ctrl in controllers.items():
        hist, m, p = run_test({**test, "controller": ctrl})
        table.append((f"{test['name']} | {name}", m))
print_metrics_table(table)

# Multiple Random Runs (same random cases for every controller)
for name, ctrl in controllers.items():
    print("\n" + name)
    metrics, _ = many_runs(controller=ctrl)
    print_mutiple_runs_summary(metrics)

# Original animation with the final controller (LQR + Kalman), default scenario
hist, m, p = run_test(dict(controller=controllers["LQR + Kalman"]))
trace_err_hist = 4 * hist["q_err"][:, 0]**2 - 1

fig, ax_anim, ax_trace, ax_w, ax_rw, ax_tau = setup_figure()
fig.set_size_inches(16, 9)   # config.FIGURE_SIZE (100x100 in) is too large for a video file
update_func = create_animation_update_function(
    hist["t"], hist["state"], hist["qd"], hist["failure"], hist["w_rw"], hist["tau_rw"],
    trace_err_hist, hist["w_cmd"], cfg.SIDE, cfg.RW_AXES, cfg.RW_OFFSET, cfg.W_RW_MAX, cfg.TAU_MAX
)

def animate(k):
    update_func(k, ax_anim, ax_trace, ax_w, ax_rw, ax_tau)

os.makedirs("results_demo", exist_ok=True)
ani = FuncAnimation(fig, animate, frames=len(hist["t"]))
ani.save("results_demo/final_controller.gif", writer="pillow", fps=10, dpi=100)  # 10 fps = real time

animate(len(hist["t"]) - 1)   # last frame
fig.savefig("results_demo/final_controller.png", dpi=100)
