from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import numpy as np
import asv_engine

app = FastAPI(title="ASV SVD Fault-Tolerant Thruster Allocation Lab")


class LiveStepRequest(BaseModel):
    eta: list[float] = Field(..., min_length=3, max_length=3)
    nu: list[float] = Field(..., min_length=3, max_length=3)
    wp_start: list[float] = Field(..., min_length=2, max_length=2)
    wp_target: list[float] = Field(..., min_length=2, max_length=2)
    health: list[float] = Field(default=[1.0, 1.0, 1.0, 1.0], min_length=4, max_length=4)
    alpha_deg: float = 45.0
    method: str = "rpica"
    fault_aware: bool = True
    tau_env: list[float] = Field(default=[-3.0, 4.5, 0.8], min_length=3, max_length=3)
    dt: float = 0.08


class MissionRequest(BaseModel):
    alpha_deg: float = 45.0
    t_fail_1: float = 15.0
    t_fail_2: float = 40.0
    fail_2_level: float = 0.0
    duration: float = 60.0


@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")


@app.post("/api/live-step")
def api_live_step(req: LiveStepRequest):
    cfg = asv_engine.ASVConfig(alpha_deg=req.alpha_deg)
    B = cfg.build_B(req.alpha_deg)
    eta = np.array(req.eta, dtype=np.float64)
    nu = np.array(req.nu, dtype=np.float64)
    wp_start = np.array(req.wp_start, dtype=np.float64)
    wp_target = np.array(req.wp_target, dtype=np.float64)
    health = np.array(req.health, dtype=np.float64)
    tau_env = np.array(req.tau_env, dtype=np.float64)

    tau_cmd, cte, head_err = asv_engine.compute_guidance_wrench(
        eta, nu, wp_start, wp_target
    )
    alloc = asv_engine.allocate_thrust(
        tau_cmd,
        B,
        health,
        cfg.u_min,
        cfg.u_max,
        method=req.method,
        fault_aware=req.fault_aware,
    )
    eta_next, nu_next = asv_engine.step_asv_rk4(
        eta, nu, alloc["tau_actual"], cfg, dt=req.dt, tau_env=tau_env
    )

    return {
        "eta": eta_next.tolist(),
        "nu": nu_next.tolist(),
        "u_cmd": [round(float(v), 2) for v in alloc["u_cmd"]],
        "wrench_error": round(alloc["wrench_error"], 4),
        "power_l2": round(alloc["power_l2"], 1),
        "singular_values": [round(float(v), 4) for v in alloc["singular_values"]],
        "rank": alloc["rank"],
        "cond": round(alloc["cond"], 3) if np.isfinite(alloc["cond"]) else None,
        "cte": round(cte, 3),
        "head_err_deg": round(head_err, 2),
        "B": [[round(float(x), 4) for x in row] for row in (B * health[np.newaxis, :])],
    }


@app.get("/api/exp1-angles")
def api_exp1():
    return {"rows": asv_engine.run_experiment_1_angle_sweep()}


@app.get("/api/exp2-saturation")
def api_exp2(alpha_deg: float = 45.0):
    return asv_engine.run_experiment_2_saturation(alpha_deg=alpha_deg)


@app.post("/api/exp3-mission")
def api_exp3(req: MissionRequest):
    scenarios = [
        ("Unaware SVD-Clip", "svd_clip", False),
        ("Aware Normal-Eq", "normal_eq", True),
        ("Aware SVD-Clip", "svd_clip", True),
        ("Aware RPICA", "rpica", True),
    ]
    runs = []
    for label, method, fa in scenarios:
        out = asv_engine.run_experiment_3_mission(
            method=method,
            fault_aware=fa,
            alpha_deg=req.alpha_deg,
            t_fail_1=req.t_fail_1,
            t_fail_2=req.t_fail_2,
            fail_2_level=req.fail_2_level,
            duration=req.duration,
        )
        out["label"] = label
        runs.append(out)
    return {"runs": runs}


@app.get("/api/exp4-benchmark")
def api_exp4(n_calls: int = 5000):
    return {"results": asv_engine.run_experiment_4_benchmark(n_calls=n_calls)}
