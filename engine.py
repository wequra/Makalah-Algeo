import time
import numpy as np
from scipy.ndimage import gaussian_filter

# D65 standard illuminant matrices
M_RGB2XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

M_XYZ2RGB = np.array([
    [ 3.2404542, -1.5371385, -0.4985314],
    [-0.9692660,  1.8760108,  0.0415560],
    [ 0.0556434, -0.2040259,  1.0572252],
], dtype=np.float64)

D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
LAB_DELTA = 6.0 / 29.0


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB in [0, 1] (..., 3) to perceptual CIELAB (D65)."""
    lin = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((np.maximum(rgb, 0.04045) + 0.055) / 1.055) ** 2.4,
    )
    xyz = lin @ M_RGB2XYZ.T
    xyz_n = xyz / D65_WHITE

    f = np.where(
        xyz_n > LAB_DELTA ** 3,
        np.cbrt(xyz_n),
        (xyz_n / (3.0 * LAB_DELTA ** 2)) + (4.0 / 29.0),
    )
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_srgb_with_oog(lab: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert CIELAB back to sRGB [0, 1] and report true sRGB out-of-gamut %."""
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + (lab[..., 1] / 500.0)
    fz = fy - (lab[..., 2] / 200.0)
    f = np.stack([fx, fy, fz], axis=-1)

    xyz_n = np.where(
        f > LAB_DELTA,
        f ** 3,
        3.0 * (LAB_DELTA ** 2) * (f - 4.0 / 29.0),
    )
    xyz = xyz_n * D65_WHITE
    lin = xyz @ M_XYZ2RGB.T

    oog_mask = np.any((lin < 0.0) | (lin > 1.0), axis=-1)
    oog_ratio = float(np.mean(oog_mask)) * 100.0

    lin_clipped = np.clip(lin, 0.0, 1.0)
    srgb = np.where(
        lin_clipped <= 0.0031308,
        12.92 * lin_clipped,
        1.055 * (np.maximum(lin_clipped, 0.0) ** (1.0 / 2.4)) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0), oog_ratio


def compute_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean vector and 3x3 covariance matrix in O(N) time."""
    mu = np.mean(X, axis=0)
    centered = X - mu
    cov = (centered.T @ centered) / X.shape[0]
    return mu, cov, centered


def matrix_power_svd(C: np.ndarray, power: float, eps: float = 1e-5) -> np.ndarray:
    """Compute C^power for a 3x3 symmetric PSD matrix via SVD."""
    U, S, _ = np.linalg.svd(C)
    S_reg = np.maximum(S, 0.0) + eps
    # Because C is symmetric PSD, U == V; using U @ diag @ U.T enforces exact symmetry.
    return (U * (S_reg ** power)) @ U.T


def compute_luminance_ssim(rgb_src: np.ndarray, rgb_out: np.ndarray) -> float:
    """Wang et al. (2004) SSIM on Rec.709 luminance channel."""
    w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    y1 = rgb_src @ w
    y2 = rgb_out @ w

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1 = gaussian_filter(y1, sigma=1.5, truncate=3.5)
    mu2 = gaussian_filter(y2, sigma=1.5, truncate=3.5)

    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = np.maximum(gaussian_filter(y1 * y1, sigma=1.5, truncate=3.5) - mu1_sq, 0.0)
    sigma2_sq = np.maximum(gaussian_filter(y2 * y2, sigma=1.5, truncate=3.5) - mu2_sq, 0.0)
    sigma12 = gaussian_filter(y1 * y2, sigma=1.5, truncate=3.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / den))


def compute_bhattacharyya_3d(rgb_a: np.ndarray, rgb_b: np.ndarray, bins: int = 16) -> float:
    """3D joint RGB histogram Bhattacharyya distance (captures cross-channel correlation)."""
    ha, _ = np.histogramdd(rgb_a.reshape(-1, 3), bins=bins, range=[(0.0, 1.0)] * 3)
    hb, _ = np.histogramdd(rgb_b.reshape(-1, 3), bins=bins, range=[(0.0, 1.0)] * 3)
    pa = ha / np.sum(ha)
    pb = hb / np.sum(hb)
    bc = float(np.sum(np.sqrt(pa * pb)))
    return float(-np.log(max(bc, 1e-12)))


def color_transfer(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    method: str = "zca",
    color_space: str = "LAB",
    pca_signs: tuple[int, int, int] = (1, 1, 1),
    alpha: float = 1.0,
    eps: float = 1e-5,
) -> dict:
    """Run SVD-based color transfer and return image + linear algebra metrics."""
    t0 = time.perf_counter()

    H, W, _ = src_rgb.shape
    if color_space == "LAB":
        Xs = srgb_to_lab(src_rgb).reshape(-1, 3)
        Xr = srgb_to_lab(ref_rgb).reshape(-1, 3)
    else:
        Xs = src_rgb.reshape(-1, 3)
        Xr = ref_rgb.reshape(-1, 3)

    mu_s, Cs, Xs_c = compute_stats(Xs)
    mu_r, Cr, _ = compute_stats(Xr)
    det_R = None

    if method == "reinhard":
        std_s = np.sqrt(np.diag(Cs) + eps)
        std_r = np.sqrt(np.diag(Cr) + eps)
        T = np.diag(std_r / std_s)
    elif method == "pca":
        Vs, Ss, _ = np.linalg.svd(Cs)
        Vr, Sr, _ = np.linalg.svd(Cr)
        S_sign = np.diag(np.array(pca_signs, dtype=np.float64))
        scale = np.sqrt(np.maximum(Sr, 0.0) + eps) / np.sqrt(np.maximum(Ss, 0.0) + eps)
        T = (Vr @ S_sign) @ np.diag(scale) @ Vs.T
        det_R = float(np.linalg.det(Vr @ S_sign @ Vs.T))
    elif method == "zca":
        Cs_inv_sqrt = matrix_power_svd(Cs, -0.5, eps=eps)
        Cr_sqrt = matrix_power_svd(Cr, 0.5, eps=eps)
        T = Cr_sqrt @ Cs_inv_sqrt
    elif method == "mk":
        Cs_sqrt = matrix_power_svd(Cs, 0.5, eps=eps)
        Cs_inv_sqrt = matrix_power_svd(Cs, -0.5, eps=eps)
        mid = matrix_power_svd(Cs_sqrt @ Cr @ Cs_sqrt, 0.5, eps=eps)
        T = Cs_inv_sqrt @ mid @ Cs_inv_sqrt
    else:
        raise ValueError(f"Unknown method: {method}")

    X_out = (Xs_c @ T.T) + mu_r
    X_blend = (1.0 - alpha) * Xs + alpha * X_out

    if color_space == "LAB":
        out_rgb, oog_ratio = lab_to_srgb_with_oog(X_blend.reshape(H, W, 3))
    else:
        oog_mask = np.any((X_blend < 0.0) | (X_blend > 1.0), axis=-1)
        oog_ratio = float(np.mean(oog_mask)) * 100.0
        out_rgb = np.clip(X_blend, 0.0, 1.0).reshape(H, W, 3)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ssim = compute_luminance_ssim(src_rgb, out_rgb)
    bhatt = compute_bhattacharyya_3d(out_rgb, ref_rgb)

    return {
        "out_rgb": out_rgb,
        "T": T.tolist(),
        "det_T": float(np.linalg.det(T)),
        "det_R": det_R,
        "ssim": ssim,
        "bhattacharyya": bhatt,
        "oog_ratio": oog_ratio,
        "elapsed_ms": elapsed_ms,
        "mu_s": mu_s.tolist(),
        "mu_r": mu_r.tolist(),
    }


def extract_3d_cloud(img_rgb: np.ndarray, color_space: str = "LAB", n_samples: int = 1200) -> dict:
    """Sample pixel cloud and 3 principal singular vectors for 3D Plotly visualization."""
    rng = np.random.default_rng(42)
    flat_rgb = img_rgb.reshape(-1, 3)
    X = srgb_to_lab(img_rgb).reshape(-1, 3) if color_space == "LAB" else flat_rgb

    mu, cov, _ = compute_stats(X)
    V, lam, _ = np.linalg.svd(cov)

    n = X.shape[0]
    idx = rng.choice(n, size=min(n, n_samples), replace=False)
    pts = X[idx]
    cols = (np.clip(flat_rgb[idx], 0.0, 1.0) * 255).astype(int)
    colors_css = [f"rgb({r},{g},{b})" for r, g, b in cols]

    axes = []
    for i in range(3):
        length = 2.0 * float(np.sqrt(max(lam[i], 0.0)))
        end = mu + length * V[:, i]
        axes.append({
            "label": f"v{i+1} (σ={np.sqrt(max(lam[i], 0.0)):.2f})",
            "start": mu.tolist(),
            "end": end.tolist(),
        })

    return {
        "x": pts[:, 0].tolist(),
        "y": pts[:, 1].tolist(),
        "z": pts[:, 2].tolist(),
        "colors": colors_css,
        "axes": axes,
    }


def run_svd_benchmark() -> list[dict]:
    """Compare Direct Thin SVD on X (N x 3) vs Covariance SVD on C (3 x 3)."""
    resolutions = [
        ("480p (854×480)", 854 * 480, 3),
        ("720p (1280×720)", 1280 * 720, 3),
        ("1080p (1920×1080)", 1920 * 1080, 3),
        ("4K (3840×2160)", 3840 * 2160, 1),
    ]
    rng = np.random.default_rng(135)
    results = []

    for label, n_pixels, repeats in resolutions:
        X = rng.standard_normal((n_pixels, 3))
        X -= X.mean(axis=0)

        t_direct = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _, S_d, Vt_d = np.linalg.svd(X, full_matrices=False)
            t_direct.append((time.perf_counter() - t0) * 1000.0)

        t_cov = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            C = (X.T @ X) / n_pixels
            _, S_c, _ = np.linalg.svd(C)
            t_cov.append((time.perf_counter() - t0) * 1000.0)

        direct_ms = float(np.mean(t_direct))
        cov_ms = float(np.mean(t_cov))
        # Verify mathematical equivalence: (S_direct^2 / N) == S_cov
        eig_err = float(np.max(np.abs((S_d ** 2) / n_pixels - S_c)))

        results.append({
            "resolution": label,
            "pixels": n_pixels,
            "direct_svd_ms": round(direct_ms, 2),
            "cov_svd_ms": round(cov_ms, 2),
            "speedup": round(direct_ms / max(cov_ms, 1e-6), 2),
            "max_eig_diff": f"{eig_err:.2e}",
        })
    return results
