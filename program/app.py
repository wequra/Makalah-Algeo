import base64
import io
from itertools import product
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
import engine

app = FastAPI(title="JJBA SVD Color Palette Shift Lab")


def decode_image(raw_bytes: bytes, max_dim: int | None = None) -> np.ndarray:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if max_dim and max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float64) / 255.0


def encode_png_b64(rgb: np.ndarray, max_dim: int | None = None) -> str:
    arr = (np.clip(rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if max_dim and max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")


@app.post("/api/transfer")
async def api_transfer(
    source: UploadFile = File(...),
    reference: UploadFile = File(...),
    method: str = Form("zca"),
    color_space: str = Form("LAB"),
    alpha: float = Form(1.0),
    s1: int = Form(1),
    s2: int = Form(1),
    s3: int = Form(1),
):
    src_rgb = decode_image(await source.read())
    ref_rgb = decode_image(await reference.read())

    res = engine.color_transfer(
        src_rgb, ref_rgb,
        method=method,
        color_space=color_space,
        pca_signs=(s1, s2, s3),
        alpha=alpha,
    )

    return {
        "source_b64": encode_png_b64(src_rgb),
        "output_b64": encode_png_b64(res["out_rgb"]),
        "metrics": {
            "ssim": round(res["ssim"], 4),
            "bhattacharyya": round(res["bhattacharyya"], 4),
            "oog_ratio": round(res["oog_ratio"], 2),
            "elapsed_ms": round(res["elapsed_ms"], 2),
            "det_T": round(res["det_T"], 4),
            "det_R": round(res["det_R"], 1) if res["det_R"] is not None else None,
        },
        "T": [[round(v, 4) for v in row] for row in res["T"]],
        "clouds": {
            "source": engine.extract_3d_cloud(src_rgb, color_space),
            "reference": engine.extract_3d_cloud(ref_rgb, color_space),
            "output": engine.extract_3d_cloud(res["out_rgb"], color_space),
        },
    }


@app.post("/api/compare")
async def api_compare(
    source: UploadFile = File(...),
    reference: UploadFile = File(...),
):
    """Run all 4 methods across RGB & CIELAB (8 experiments) for paper tables."""
    src_rgb = decode_image(await source.read())
    ref_rgb = decode_image(await reference.read())

    rows = []
    for space in ["RGB", "LAB"]:
        for method in ["reinhard", "pca", "zca", "mk"]:
            res = engine.color_transfer(src_rgb, ref_rgb, method=method, color_space=space)
            rows.append({
                "color_space": space,
                "method": method.upper(),
                "ssim": round(res["ssim"], 4),
                "bhattacharyya": round(res["bhattacharyya"], 4),
                "oog_ratio": round(res["oog_ratio"], 2),
                "elapsed_ms": round(res["elapsed_ms"], 2),
                "det_T": round(res["det_T"], 4),
                "thumb_b64": encode_png_b64(res["out_rgb"], max_dim=480),
            })
    return {"rows": rows}


@app.post("/api/pca-signs")
async def api_pca_signs(
    source: UploadFile = File(...),
    reference: UploadFile = File(...),
    color_space: str = Form("LAB"),
):
    """Explore all 8 singular vector sign combinations (+1/-1)^3 in SVD-PCA."""
    src_rgb = decode_image(await source.read())
    ref_rgb = decode_image(await reference.read())

    variants = []
    for signs in product([1, -1], repeat=3):
        res = engine.color_transfer(
            src_rgb, ref_rgb,
            method="pca",
            color_space=color_space,
            pca_signs=signs,
        )
        variants.append({
            "signs": list(signs),
            "det_R": round(res["det_R"], 1),
            "ssim": round(res["ssim"], 4),
            "bhattacharyya": round(res["bhattacharyya"], 4),
            "oog_ratio": round(res["oog_ratio"], 2),
            "thumb_b64": encode_png_b64(res["out_rgb"], max_dim=480),
        })
    return {"variants": variants}


@app.get("/api/benchmark")
def api_benchmark():
    return {"results": engine.run_svd_benchmark()}
