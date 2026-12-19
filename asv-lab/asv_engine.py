import time
import numpy as np


class ASVConfig:
    """Physical and hydrodynamic parameters for a ~1.5 m X-configuration ASV."""

    def __init__(
        self,
        lx: float = 0.45,
        ly: float = 0.35,
        alpha_deg: float = 45.0,
        u_min: float = -30.0,
        u_max: float = 40.0,
    ):
        self.lx = lx
        self.ly = ly
        self.alpha_deg = alpha_deg
        self.alpha_rad = np.deg2rad(alpha_deg)
        self.u_min = u_min
        self.u_max = u_max

        # 3-DOF inertia (rigid body + added mass) and hydrodynamic damping
        self.M = np.diag([28.0, 35.0, 4.5])
        self.M_inv = np.linalg.inv(self.M)
        self.D_lin = np.diag([14.0, 22.0, 3.2])
        self.D_quad = np.diag([6.0, 12.0, 1.5])

    def build_B(self, alpha_deg: float | None = None) -> np.ndarray:
        """Build the 3x4 thruster configuration matrix B(alpha)."""
        a = self.alpha_rad if alpha_deg is None else np.deg2rad(alpha_deg)
        c, s = np.cos(a), np.sin(a)
        d = self.lx * s + self.ly * c
        return np.array(
            [
                [c, c, c, c],
                [s, -s, -s, s],
                [d, -d, d, -d],
            ],
            dtype=np.float64,
        )


def svd_weighted_pinv(
    B: np.ndarray,
    W_diag: np.ndarray,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute W^(-1/2) * (B * W^(-1/2))^+ via truncated SVD."""
    w_inv_sqrt = 1.0 / np.sqrt(W_diag)
    B_w = B * w_inv_sqrt[np.newaxis, :]
    U, S, Vt = np.linalg.svd(B_w, full_matrices=False)
    S_inv = np.divide(1.0, S, out=np.zeros_like(S), where=S > tol)
    pinv_w = (Vt.T * S_inv[np.newaxis, :]) @ U.T
    return (w_inv_sqrt[:, np.newaxis] * pinv_w), S


def allocate_thrust(
    tau_cmd: np.ndarray,
    B: np.ndarray,
    health: np.ndarray,
    u_min: float,
    u_max: float,
    method: str = "rpica",
    weights: np.ndarray | None = None,
    fault_aware: bool = True,
) -> dict:
    """
    Allocate desired 3-DOF wrench tau_cmd = [Fx, Fy, Mz] to 4 thrusters.
    Methods: 'normal_eq', 'svd_clip', 'nullspace', 'rpica'.
    """
    t0 = time.perf_counter()
    m = B.shape[1]
    W_diag = (
        np.ones(m, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    health_arr = np.asarray(health, dtype=np.float64)
    B_model = B * health_arr[np.newaxis, :] if fault_aware else B.copy()
    B_true = B * health_arr[np.newaxis, :]

    iterations = 1
    singular_fail = False

    if method == "normal_eq":
        gram = B_model @ B_model.T
        if np.linalg.cond(gram) > 1e10:
            u_raw = np.zeros(m)
            singular_fail = True
        else:
            try:
                u_raw = B_model.T @ np.linalg.solve(gram, tau_cmd)
            except np.linalg.LinAlgError:
                u_raw = np.zeros(m)
                singular_fail = True
        u_cmd = np.clip(u_raw, u_min, u_max)

    elif method == "svd_clip":
        B_pinv, _ = svd_weighted_pinv(B_model, W_diag)
        u_cmd = np.clip(B_pinv @ tau_cmd, u_min, u_max)

    elif method == "nullspace":
        B_pinv, _ = svd_weighted_pinv(B_model, W_diag)
        u_star = B_pinv @ tau_cmd
        _, S_full, Vt_full = np.linalg.svd(B_model, full_matrices=True)
        rank_m = int(np.sum(S_full > 1e-6))

        if rank_m == 3 and m == 4:
            v_null = Vt_full[3, :]
            c_low, c_high = -np.inf, np.inf
            for i in range(m):
                vi = v_null[i]
                if abs(vi) > 1e-9:
                    b1 = (u_min - u_star[i]) / vi
                    b2 = (u_max - u_star[i]) / vi
                    c_low = max(c_low, min(b1, b2))
                    c_high = min(c_high, max(b1, b2))
                elif u_star[i] < u_min or u_star[i] > u_max:
                    c_low, c_high = 1.0, -1.0

            if c_low <= c_high:
                c_opt = float(np.clip(0.0, c_low, c_high))
                u_cmd = np.clip(u_star + c_opt * v_null, u_min, u_max)
            else:
                c_mid = 0.5 * (c_low + c_high)
                u_cmd = np.clip(u_star + c_mid * v_null, u_min, u_max)
        else:
            u_cmd = np.clip(u_star, u_min, u_max)

    elif method == "rpica":
        u_cmd = np.zeros(m, dtype=np.float64)
        free = [
            i for i in range(m)
            if (health_arr[i] > 1e-6 if fault_aware else True)
        ]
        tau_rem = tau_cmd.copy()
        iterations = 0

        while free:
            iterations += 1
            B_f = B_model[:, free]
            W_f = W_diag[free]
            B_f_pinv, _ = svd_weighted_pinv(B_f, W_f)
            u_f = B_f_pinv @ tau_rem

            over = u_f - u_max
            under = u_min - u_f
            violations = np.maximum(over, under)
            max_idx_local = int(np.argmax(violations))

            if violations[max_idx_local] <= 1e-9:
                for idx_local, idx_global in enumerate(free):
                    u_cmd[idx_global] = u_f[idx_local]
                break

            lock_global = free[max_idx_local]
            clamped_val = u_max if u_f[max_idx_local] > u_max else u_min
            u_cmd[lock_global] = clamped_val
            tau_rem = tau_rem - B_model[:, lock_global] * clamped_val
            free.pop(max_idx_local)

    else:
        raise ValueError(f"Unknown allocation method: {method}")

    elapsed_us = (time.perf_counter() - t0) * 1e6
    tau_actual = B_true @ u_cmd
    wrench_err = float(np.linalg.norm(tau_cmd - tau_actual))

    f_cmd = tau_cmd[:2]
    f_act = tau_actual[:2]
    n_cmd, n_act = float(np.linalg.norm(f_cmd)), float(np.linalg.norm(f_act))
    if n_cmd > 1e-6 and n_act > 1e-6:
        cos_ang = float(np.clip(np.dot(f_cmd, f_act) / (n_cmd * n_act), -1.0, 1.0))
        ang_err_deg = float(np.rad2deg(np.arccos(cos_ang)))
    else:
        ang_err_deg = 0.0

    power_l2 = float(np.dot(u_cmd, u_cmd))
    singular_vals = np.linalg.svd(B_true, compute_uv=False)
    rank = int(np.sum(singular_vals > 1e-6))
    cond = (
        float(singular_vals[0] / singular_vals[-1])
        if singular_vals[-1] > 1e-9
        else float("inf")
    )

    return {
        "u_cmd": u_cmd,
        "tau_actual": tau_actual,
        "wrench_error": wrench_err,
        "ang_error_deg": ang_err_deg,
        "power_l2": power_l2,
        "singular_values": singular_vals,
        "rank": rank,
        "cond": cond,
        "iterations": iterations,
        "elapsed_us": elapsed_us,
        "singular_fail": singular_fail,
    }


def step_asv_rk4(
    eta: np.ndarray,
    nu: np.ndarray,
    tau_actual: np.ndarray,
    cfg: ASVConfig,
    dt: float = 0.05,
    tau_env: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance 3-DOF Fossen ASV dynamics by one timestep dt using RK4."""
    dist = np.zeros(3) if tau_env is None else tau_env

    def deriv(state_eta: np.ndarray, state_nu: np.ndarray):
        psi = state_eta[2]
        c, s = np.cos(psi), np.sin(psi)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

        u, v, r = state_nu
        m11, m22 = cfg.M[0, 0], cfg.M[1, 1]
        C_nu = np.array([-m22 * v * r, m11 * u * r, (m22 - m11) * u * v])
        D_nu = (cfg.D_lin @ state_nu) + (cfg.D_quad @ (np.abs(state_nu) * state_nu))

        d_eta = R @ state_nu
        d_nu = cfg.M_inv @ (tau_actual + dist - C_nu - D_nu)
        return d_eta, d_nu

    k1_e, k1_n = deriv(eta, nu)
    k2_e, k2_n = deriv(eta + 0.5 * dt * k1_e, nu + 0.5 * dt * k1_n)
    k3_e, k3_n = deriv(eta + 0.5 * dt * k2_e, nu + 0.5 * dt * k2_n)
    k4_e, k4_n = deriv(eta + dt * k3_e, nu + dt * k3_n)

    eta_next = eta + (dt / 6.0) * (k1_e + 2.0 * k2_e + 2.0 * k3_e + k4_e)
    eta_next[2] = (eta_next[2] + np.pi) % (2.0 * np.pi) - np.pi
    nu_next = nu + (dt / 6.0) * (k1_n + 2.0 * k2_n + 2.0 * k3_n + k4_n)
    return eta_next, nu_next


def compute_guidance_wrench(
    eta: np.ndarray,
    nu: np.ndarray,
    wp_start: np.ndarray,
    wp_target: np.ndarray,
    kp_pos: float = 12.0,
    kd_vel: float = 14.0,
    kp_yaw: float = 16.0,
    kd_yaw: float = 7.0,
) -> tuple[np.ndarray, float, float]:
    """3-DOF body-frame PD waypoint and heading tracker."""
    pos = eta[:2]
    psi = eta[2]

    seg = wp_target - wp_start
    seg_len = float(np.linalg.norm(seg))
    if seg_len > 1e-6:
        seg_u = seg / seg_len
        rel = pos - wp_start
        cte = float(abs(seg_u[0] * rel[1] - seg_u[1] * rel[0]))
    else:
        cte = 0.0

    e_world = wp_target - pos
    dist = float(np.linalg.norm(e_world))
    psi_des = float(np.arctan2(e_world[1], e_world[0])) if dist > 0.35 else psi
    e_psi = float((psi_des - psi + np.pi) % (2.0 * np.pi) - np.pi)

    c, s = np.cos(psi), np.sin(psi)
    R_T = np.array([[c, s], [-s, c]])
    e_body = R_T @ e_world

    f_body = kp_pos * e_body - kd_vel * nu[:2]
    f_norm = float(np.linalg.norm(f_body))
    if f_norm > 62.0:
        f_body = f_body * (62.0 / f_norm)

    mz = float(np.clip(kp_yaw * e_psi - kd_yaw * nu[2], -22.0, 22.0))
    tau_cmd = np.array([f_body[0], f_body[1], mz], dtype=np.float64)
    return tau_cmd, cte, float(np.rad2deg(abs(e_psi)))


# =====================================================================
# Experiment Runners (Section IV of the IF2123 Paper)
# =====================================================================

def run_experiment_1_angle_sweep(cfg: ASVConfig | None = None) -> list[dict]:
    """Exp 1: Singular values, cond(B), and float32 normal-eq vs SVD error."""
    cfg = cfg or ASVConfig()
    angles = list(range(5, 86, 5))
    tau_probe = np.array([50.0, 30.0, 10.0], dtype=np.float64)
    rows = []

    for deg in angles:
        B = cfg.build_B(deg)
        s_h = np.linalg.svd(B, compute_uv=False)
        cond_h = float(s_h[0] / s_h[-1])

        B_f1 = B[:, [0, 2, 3]]
        s_f1 = np.linalg.svd(B_f1, compute_uv=False)
        cond_f1 = float(s_f1[0] / s_f1[-1])
        det_f1 = abs(float(np.linalg.det(B_f1)))

        B32 = B.astype(np.float32)
        tau32 = tau_probe.astype(np.float32)
        u_ne32 = B32.T @ np.linalg.solve(B32 @ B32.T, tau32)
        U32, S32, Vt32 = np.linalg.svd(B32, full_matrices=False)
        u_svd32 = (Vt32.T * (1.0 / S32)) @ (U32.T @ tau32)

        u_ref, _ = svd_weighted_pinv(B, np.ones(4))
        u_exact = u_ref @ tau_probe
        err_ne32 = float(np.linalg.norm(u_ne32.astype(np.float64) - u_exact))
        err_svd32 = float(np.linalg.norm(u_svd32.astype(np.float64) - u_exact))

        rad = np.deg2rad(deg)
        rows.append(
            {
                "alpha_deg": deg,
                "sigma_x": round(float(2.0 * np.cos(rad)), 4),
                "sigma_y": round(float(2.0 * np.sin(rad)), 4),
                "sigma_psi": round(float(2.0 * (cfg.lx * np.sin(rad) + cfg.ly * np.cos(rad))), 4),
                "cond_healthy": round(cond_h, 4),
                "cond_1fault": round(cond_f1, 4),
                "det_1fault": round(det_f1, 4),
                "err_ne_f32": float(f"{err_ne32:.3e}"),
                "err_svd_f32": float(f"{err_svd32:.3e}"),
            }
        )
    return rows


def run_experiment_2_saturation(
    cfg: ASVConfig | None = None,
    alpha_deg: float = 45.0,
) -> dict:
    """Exp 2: 500-wrench saturation stress test across 4 allocation methods."""
    cfg = cfg or ASVConfig(alpha_deg=alpha_deg)
    B = cfg.build_B(alpha_deg)
    health = np.ones(4)

    fx_vals = np.linspace(-80.0, 120.0, 10)
    fy_vals = np.linspace(-70.0, 70.0, 10)
    mz_vals = np.linspace(-35.0, 35.0, 5)
    wrenches = [
        np.array([fx, fy, mz])
        for fx in fx_vals
        for fy in fy_vals
        for mz in mz_vals
    ]

    summary = []
    for method in ["normal_eq", "svd_clip", "nullspace", "rpica"]:
        errs, ang_errs, powers, iters = [], [], [], []
        exact_cnt = 0
        for tau in wrenches:
            res = allocate_thrust(tau, B, health, cfg.u_min, cfg.u_max, method=method)
            errs.append(res["wrench_error"])
            ang_errs.append(res["ang_error_deg"])
            powers.append(res["power_l2"])
            iters.append(res["iterations"])
            if res["wrench_error"] < 1e-4:
                exact_cnt += 1

        summary.append(
            {
                "method": method,
                "mean_wrench_err": round(float(np.mean(errs)), 4),
                "max_wrench_err": round(float(np.max(errs)), 4),
                "mean_ang_err_deg": round(float(np.mean(ang_errs)), 3),
                "exact_match_pct": round(100.0 * exact_cnt / len(wrenches), 2),
                "mean_power_l2": round(float(np.mean(powers)), 2),
                "mean_iters": round(float(np.mean(iters)), 2),
            }
        )
    return {"summary": summary}


def run_experiment_3_mission(
    method: str = "rpica",
    fault_aware: bool = True,
    alpha_deg: float = 45.0,
    t_fail_1: float = 15.0,
    t_fail_2: float = 40.0,
    fail_2_level: float = 0.0,
    duration: float = 60.0,
    dt: float = 0.05,
) -> dict:
    """Exp 3: 60s closed-loop square mission under cross-current and faults."""
    cfg = ASVConfig(alpha_deg=alpha_deg)
    B = cfg.build_B(alpha_deg)

    waypoints = [
        np.array([20.0, 0.0]),
        np.array([20.0, 20.0]),
        np.array([0.0, 20.0]),
        np.array([0.0, 0.0]),
    ]
    wp_idx = 0
    wp_start = np.array([0.0, 0.0])

    eta = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    nu = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    tau_env = np.array([-3.0, 4.5, 0.8], dtype=np.float64)

    steps = int(duration / dt)
    history = []
    ctes, head_errs, wrench_errs, energies = [], [], [], []
    singular_fails = 0
    waypoints_reached = 0

    for k in range(steps):
        t = k * dt
        health = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        if t >= t_fail_1:
            health[1] = 0.0
        if t >= t_fail_2:
            health[2] = fail_2_level

        wp_target = waypoints[wp_idx]
        if float(np.linalg.norm(wp_target - eta[:2])) < 1.2:
            waypoints_reached += 1
            wp_start = wp_target.copy()
            wp_idx = (wp_idx + 1) % len(waypoints)
            wp_target = waypoints[wp_idx]

        tau_cmd, cte, head_err = compute_guidance_wrench(eta, nu, wp_start, wp_target)
        alloc = allocate_thrust(
            tau_cmd, B, health, cfg.u_min, cfg.u_max,
            method=method, fault_aware=fault_aware,
        )
        if alloc["singular_fail"]:
            singular_fails += 1

        eta, nu = step_asv_rk4(eta, nu, alloc["tau_actual"], cfg, dt=dt, tau_env=tau_env)

        ctes.append(cte)
        head_errs.append(head_err)
        wrench_errs.append(alloc["wrench_error"])
        energies.append(alloc["power_l2"] * dt)

        if k % 4 == 0:
            history.append(
                {
                    "t": round(t, 2),
                    "x": round(float(eta[0]), 3),
                    "y": round(float(eta[1]), 3),
                    "psi": round(float(eta[2]), 4),
                    "u": [round(float(v), 2) for v in alloc["u_cmd"]],
                    "health": [round(float(v), 2) for v in health],
                    "wrench_error": round(alloc["wrench_error"], 3),
                    "cte": round(cte, 3),
                    "rank": alloc["rank"],
                }
            )

    return {
        "metrics": {
            "cte_rmse_m": round(float(np.sqrt(np.mean(np.square(ctes)))), 4),
            "cte_max_m": round(float(np.max(ctes)), 4),
            "heading_rmse_deg": round(float(np.sqrt(np.mean(np.square(head_errs)))), 2),
            "mean_wrench_err_n": round(float(np.mean(wrench_errs)), 4),
            "total_energy": round(float(np.sum(energies)), 1),
            "waypoints_reached": waypoints_reached,
            "singular_fails": singular_fails,
        },
        "history": history,
    }


def run_experiment_4_benchmark(n_calls: int = 5000) -> list[dict]:
    """Exp 4: Latency benchmark (mean & p99 in microseconds)."""
    cfg = ASVConfig(alpha_deg=45.0)
    B = cfg.build_B(45.0)
    health = np.ones(4)
    rng = np.random.default_rng(13525054)
    taus = np.column_stack(
        [
            rng.uniform(-80.0, 120.0, n_calls),
            rng.uniform(-70.0, 70.0, n_calls),
            rng.uniform(-35.0, 35.0, n_calls),
        ]
    )

    results = []
    for method in ["normal_eq", "svd_clip", "nullspace", "rpica"]:
        latencies = np.empty(n_calls, dtype=np.float64)
        for i in range(n_calls):
            res = allocate_thrust(taus[i], B, health, cfg.u_min, cfg.u_max, method=method)
            latencies[i] = res["elapsed_us"]
        mean_us = float(np.mean(latencies))
        p99_us = float(np.percentile(latencies, 99))
        results.append(
            {
                "method": method,
                "calls": n_calls,
                "mean_us": round(mean_us, 2),
                "p99_us": round(p99_us, 2),
                "max_loop_hz": int(1e6 / max(p99_us, 1.0)),
            }
        )
    return results
