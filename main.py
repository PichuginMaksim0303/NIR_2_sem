# main.py
# Аппроксимация облака (x,y,z) из .ply тензорным B-сплайном (МНК/IRLS + регуляризация)
# Улучшения: IRLS (Huber) --robust, квантильные узлы --knots quantile, весы по плотности --density_weights
# Визуализация: plotly (опционально) --viz

from __future__ import annotations
import os, sys, json, math, time, argparse
from typing import Tuple, Dict

import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix, diags, identity
from scipy.sparse.linalg import spsolve, cg, LinearOperator
from plyfile import PlyData, PlyElement

# --- optional viz ---
try:
    import plotly.graph_objects as go
    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False

# --- optional sklearn for density weights ---
try:
    from sklearn.neighbors import NearestNeighbors
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False


# ==========================
# IO
# ==========================

def load_ply_vertices(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"PLY file not found: {path}")
    ply = PlyData.read(path)

    vertex_el = None
    for el in ply.elements:
        if el.name == 'vertex':
            vertex_el = el
            break
    if vertex_el is None:
        raise ValueError("PLY has no 'vertex' element.")
    for field in ('x', 'y', 'z'):
        if field not in vertex_el.data.dtype.names:
            raise ValueError(f"PLY vertex element has no '{field}' field.")

    x = np.asarray(vertex_el.data['x'], dtype=np.float64)
    y = np.asarray(vertex_el.data['y'], dtype=np.float64)
    z = np.asarray(vertex_el.data['z'], dtype=np.float64)

    data = np.stack([x, y, z], axis=1)
    mask = np.isfinite(data).all(axis=1)
    if mask.sum() == 0:
        raise ValueError("No valid vertices (NaN/Inf).")
    dropped = data.shape[0] - mask.sum()
    if dropped > 0:
        print(f"[warn] Dropped {dropped} invalid (NaN/Inf) vertices.")
    return data[mask]


def save_metrics(out_dir: str, metrics: Dict[str, float]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")


def save_model_json(out_dir: str,
                    nx: int, ny: int, kx: int, ky: int,
                    lam: float, reg: str,
                    knots_u: np.ndarray, knots_v: np.ndarray,
                    ctrl: np.ndarray,
                    x_min: float, x_max: float, y_min: float, y_max: float,
                    knots: str, robust: bool, density: bool) -> None:
    os.makedirs(out_dir, exist_ok=True)
    model = {
        "nx": int(nx), "ny": int(ny),
        "kx": int(kx), "ky": int(ky),
        "lambda": float(lam),
        "reg": str(reg),
        "knots_strategy": str(knots),
        "robust": bool(robust),
        "density_weights": bool(density),
        "knots_u": knots_u.tolist(),
        "knots_v": knots_v.tolist(),
        "control_points_shape": [int(ny), int(nx)],
        "control_points": ctrl.reshape(ny, nx).tolist(),
        "min_x": float(x_min), "max_x": float(x_max),
        "min_y": float(y_min), "max_y": float(y_max)
    }
    with open(os.path.join(out_dir, "model.json"), "w", encoding="utf-8") as f:
        json.dump(model, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "readme.txt"), "w", encoding="utf-8") as f:
        f.write(
            "Model file: model.json\n"
            "- Control points stored as a ny x nx list in row-major order (q along y, p along x).\n"
            "- knots_u / knots_v are B-spline knot vectors (open-uniform or quantile-based).\n"
            "- Degrees: kx, ky. Regularization: reg, lambda. robust/density flags.\n"
            "- min/max of x,y map [0,1]x[0,1] to original coordinates.\n"
        )


def save_grid_ply(out_path: str, X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> None:
    G = X.size
    verts = np.empty(G, dtype=[('x', 'f8'), ('y', 'f8'), ('z', 'f8')])
    verts['x'] = X.reshape(-1)
    verts['y'] = Y.reshape(-1)
    verts['z'] = Z.reshape(-1)
    el = PlyElement.describe(verts, 'vertex')
    PlyData([el], text=True).write(out_path)


# ==========================
# Normalization / Params
# ==========================

def normalize_to_unit_interval(a: np.ndarray) -> Tuple[np.ndarray, float, float]:
    a_min = float(np.min(a))
    a_max = float(np.max(a))
    if a_max - a_min < 1e-12:
        raise ValueError("Degenerate axis range (max - min < eps).")
    an = (a - a_min) / (a_max - a_min)
    return np.clip(an, 0.0, 1.0 - 1e-15), a_min, a_max


# ==========================
# Knots / Basis
# ==========================

def open_uniform_knots(n_ctrl: int, degree: int) -> np.ndarray:
    if n_ctrl <= degree:
        raise ValueError("n_ctrl must be > degree.")
    m = n_ctrl + degree + 1
    U = np.zeros(m, dtype=np.float64)
    U[-(degree+1):] = 1.0
    num_interior = m - 2*(degree+1)
    if num_interior > 0:
        U[degree+1:degree+1+num_interior] = np.linspace(1/(num_interior+1),
                                                        num_interior/(num_interior+1),
                                                        num_interior)
    return U


def quantile_knots(n_ctrl: int, degree: int, params: np.ndarray) -> np.ndarray:
    if n_ctrl <= degree:
        raise ValueError("n_ctrl must be > degree.")
    m = n_ctrl + degree + 1
    U = np.zeros(m, dtype=np.float64)
    U[-(degree+1):] = 1.0
    num_interior = m - 2*(degree+1)
    if num_interior > 0:
        qs = np.linspace(1/(num_interior+1), num_interior/(num_interior+1), num_interior)
        U[degree+1:degree+1+num_interior] = np.quantile(params, qs)
    return U


def find_span(n_ctrl: int, degree: int, knots: np.ndarray, t: float) -> int:
    if t >= knots[n_ctrl]:
        return n_ctrl - 1
    if t <= knots[degree]:
        return degree
    low, high = degree, n_ctrl
    mid = (low + high) // 2
    while t < knots[mid] or t >= knots[mid + 1]:
        if t < knots[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) // 2
    return mid


def basis_functions(degree: int, knots: np.ndarray, span: int, t: float) -> np.ndarray:
    N = np.zeros(degree + 1, dtype=np.float64)
    N[0] = 1.0
    left = np.zeros(degree + 1, dtype=np.float64)
    right = np.zeros(degree + 1, dtype=np.float64)
    for j in range(1, degree + 1):
        left[j] = t - knots[span + 1 - j]
        right[j] = knots[span + j] - t
        saved = 0.0
        for r in range(0, j):
            denom = right[r + 1] + left[j - r]
            temp = 0.0 if denom == 0.0 else N[r] / denom
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    return N


# ==========================
# Design matrix
# ==========================

def assemble_design_matrix(u: np.ndarray, v: np.ndarray,
                           nx: int, ny: int,
                           kx: int, ky: int,
                           U: np.ndarray, V: np.ndarray) -> csr_matrix:
    N = u.shape[0]
    supp_x = kx + 1
    supp_y = ky + 1
    block = supp_x * supp_y

    data = np.empty(N * block, dtype=np.float64)
    rows = np.empty(N * block, dtype=np.int64)
    cols = np.empty(N * block, dtype=np.int64)

    ptr = 0
    for i in range(N):
        ui = min(max(float(u[i]), 0.0), 1.0 - 1e-15)
        vi = min(max(float(v[i]), 0.0), 1.0 - 1e-15)

        span_u = find_span(nx, kx, U, ui)
        span_v = find_span(ny, ky, V, vi)

        Nu = basis_functions(kx, U, span_u, ui)
        Nv = basis_functions(ky, V, span_v, vi)

        p0 = span_u - kx
        q0 = span_v - ky

        for a in range(supp_y):
            q = q0 + a
            for b in range(supp_x):
                p = p0 + b
                data[ptr] = Nu[b] * Nv[a]
                rows[ptr] = i
                cols[ptr] = p + q * nx
                ptr += 1

    Phi = csr_matrix((data, (rows, cols)), shape=(N, nx * ny))
    return Phi


# ==========================
# Regularizers
# ==========================

def build_regularizer(kind: str, nx: int, ny: int, alpha: float = 1.0) -> csr_matrix:
    n = nx * ny
    if kind == 'identity':
        return identity(n, format='csr') * alpha
    if kind == 'laplacian':
        diags_data, diags_offsets = [], []
        diags_data.append(np.full(n, -4.0)); diags_offsets.append(0)
        off_p1 = np.ones(n - 1); off_m1 = np.ones(n - 1)
        for q in range(ny):
            row_start = q * nx
            row_end = (q + 1) * nx - 1
            off_p1[row_end - q] = 0.0
            off_m1[row_start - q] = 0.0
        diags_data += [off_p1, off_m1]; diags_offsets += [1, -1]
        off_py = np.ones(n - nx)
        diags_data += [off_py, off_py]; diags_offsets += [nx, -nx]
        L = diags(diags_data, diags_offsets, shape=(n, n), format='csr')
        return (L * (-1.0)) * alpha
    raise ValueError(f"Unknown regularizer kind: {kind}")


# ==========================
# Solvers
# ==========================

def solve_lsq(Phi: csr_matrix, z: np.ndarray, lam: float, R: csr_matrix) -> np.ndarray:
    AtA = (Phi.T @ Phi).tocsr()
    A = AtA + (R * lam)
    b = Phi.T @ z
    try:
        c = spsolve(A, b)
        if np.any(~np.isfinite(c)):
            raise Exception("Non-finite solution from spsolve.")
        return c
    except Exception as e:
        print(f"[warn] spsolve failed ({e}). Trying CG...")
        def mv(x): return A @ x
        linop = LinearOperator(A.shape, matvec=mv)
        c, info = cg(linop, b, maxiter=2000, tol=1e-8)
        if info != 0:
            raise RuntimeError(f"CG did not converge, info={info}")
        return c


def solve_lsq_weighted(Phi: csr_matrix, z: np.ndarray, lam: float, R: csr_matrix, w: np.ndarray) -> np.ndarray:
    W = sparse.diags(w, 0, shape=(Phi.shape[0], Phi.shape[0]))
    AtA = (Phi.T @ W @ Phi).tocsr()
    b = Phi.T @ (w * z)
    A = AtA + (R * lam)
    return spsolve(A, b)


def solve_lsq_irls(Phi: csr_matrix, z: np.ndarray, lam: float, R: csr_matrix,
                   iters: int = 6, delta: float = 1.345,
                   base_weights: np.ndarray | None = None) -> np.ndarray:
    if base_weights is None:
        base_weights = np.ones_like(z)
    w = base_weights.copy()
    c = np.zeros(Phi.shape[1], dtype=np.float64)
    for _ in range(iters):
        W = sparse.diags(w, 0, shape=(Phi.shape[0], Phi.shape[0]))
        AtA = (Phi.T @ W @ Phi).tocsr()
        b = Phi.T @ (w * z)
        A = AtA + (R * lam)
        c = spsolve(A, b)
        r = Phi @ c - z
        abs_r = np.abs(r)
        w_huber = np.where(abs_r <= delta, 1.0, delta / (abs_r + 1e-12))
        w = base_weights * w_huber
    return c


# ==========================
# Metrics / sampling / viz
# ==========================

def predict(Phi: csr_matrix, c: np.ndarray) -> np.ndarray:
    return Phi @ c


def compute_metrics(z: np.ndarray, z_hat: np.ndarray) -> Dict[str, float]:
    resid = z_hat - z
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    var = np.var(z)
    r2 = float(1.0 - np.mean(resid ** 2) / var) if var > 0 else float('nan')
    maxabs = float(np.max(np.abs(resid)))
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MaxAbs": maxabs}


def sample_surface(nx: int, ny: int, kx: int, ky: int,
                   U: np.ndarray, V: np.ndarray,
                   ctrl: np.ndarray,
                   grid: int,
                   x_min: float, x_max: float, y_min: float, y_max: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ctrl_grid = ctrl.reshape(ny, nx)  # [q, p]
    us = np.linspace(0.0, 1.0 - 1e-15, grid)
    vs = np.linspace(0.0, 1.0 - 1e-15, grid)

    Xg = np.empty((grid, grid), dtype=np.float64)
    Yg = np.empty((grid, grid), dtype=np.float64)
    Zg = np.empty((grid, grid), dtype=np.float64)

    for j, vv in enumerate(vs):
        span_v = find_span(ny, ky, V, vv)
        Nv = basis_functions(ky, V, span_v, vv)
        q0 = span_v - ky
        for i, uu in enumerate(us):
            span_u = find_span(nx, kx, U, uu)
            Nu = basis_functions(kx, U, span_u, uu)
            p0 = span_u - kx
            s = 0.0
            for a in range(ky + 1):
                q = q0 + a
                row = ctrl_grid[q]
                for b in range(kx + 1):
                    p = p0 + b
                    s += Nv[a] * Nu[b] * row[p]
            Zg[j, i] = s

    Xg[...] = x_min + us * (x_max - x_min)
    Yg[...] = (y_min + vs[:, None] * (y_max - y_min))
    return Xg, Yg, Zg


def _subsample_points(x: np.ndarray, y: np.ndarray, z: np.ndarray, max_points: int, seed: int = 42):
    n = x.shape[0]
    if n <= max_points:
        return x, y, z
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_points, replace=False)
    return x[idx], y[idx], z[idx]


def save_visualization_html(out_dir: str,
                            Xg: np.ndarray, Yg: np.ndarray, Zg: np.ndarray,
                            x: np.ndarray, y: np.ndarray, z: np.ndarray,
                            title: str = "B-spline Surface Fit",
                            max_points: int = 20000,
                            residual_grid: np.ndarray | None = None) -> str:
    if not _HAS_PLOTLY:
        raise RuntimeError("Plotly is not installed. Run: pip install plotly")
    xs, ys, zs = _subsample_points(x, y, z, max_points=max_points, seed=42)
    surf = go.Surface(x=Xg, y=Yg, z=Zg, showscale=False, opacity=0.9, name="B-spline surface")
    pts = go.Scatter3d(x=xs, y=ys, z=zs, mode='markers', marker=dict(size=2), name="Input points")
    fig = go.Figure(data=[surf, pts])
    fig.update_layout(title=title, scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                                              aspectmode="data"),
                      margin=dict(l=0, r=0, t=40, b=0))
    if residual_grid is not None:
        res_surf = go.Surface(x=Xg, y=Yg, z=residual_grid, coloraxis="coloraxis", name="Residuals surface")
        fig2 = go.Figure(data=[res_surf])
        fig2.update_layout(title="Residuals on regular grid",
                           scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Residual",
                                      aspectmode="data"),
                           margin=dict(l=0, r=0, t=40, b=0),
                           coloraxis={'colorscale': 'RdBu'})
        fig2.write_html(os.path.join(out_dir, "residuals_view.html"), include_plotlyjs="cdn")
    out_path = os.path.join(out_dir, "surface_view.html")
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


# ==========================
# Density weights
# ==========================

def density_weights(x: np.ndarray, y: np.ndarray, k: int = 8) -> np.ndarray:
    if not _HAS_SKLEARN:
        print("[warn] scikit-learn not installed -> density_weights disabled.")
        return np.ones_like(x)
    XY = np.column_stack([x, y])
    n_neighbors = min(max(k, 2), XY.shape[0])
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(XY)
    dist, _ = nbrs.kneighbors(XY)
    # среднее расстояние до соседей 2..k
    if dist.shape[1] >= 2:
        d = dist[:, 1:].mean(axis=1)
    else:
        d = dist[:, 0]
    w = d / (np.median(d) + 1e-12)
    return np.clip(w, 0.25, 4.0).astype(np.float64)


# ==========================
# CLI
# ==========================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="B-spline surface LSQ/IRLS fit for (x,y,z) from .ply",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--in", dest="inp", type=str, default=None, help="Input .ply (vertices x,y,z)")
    p.add_argument("--nx", type=int, default=30, help="Control points along x (must be > kx)")
    p.add_argument("--ny", type=int, default=30, help="Control points along y (must be > ky)")
    p.add_argument("--kx", type=int, default=3, choices=[2, 3, 4], help="Spline degree (x)")
    p.add_argument("--ky", type=int, default=3, choices=[2, 3, 4], help="Spline degree (y)")
    p.add_argument("--lambda", dest="lam", type=float, default=1e-3, help="Tikhonov regularization")
    p.add_argument("--reg", type=str, default="identity", choices=["identity", "laplacian"], help="Regularizer type")
    p.add_argument("--knots", type=str, default="uniform", choices=["uniform","quantile"], help="Knot placement strategy")
    p.add_argument("--robust", action="store_true", help="IRLS with Huber loss")
    p.add_argument("--density_weights", action="store_true",
                   help="Compensate non-uniform density by kNN distances")
    p.add_argument("--grid", type=int, default=200, help="Grid size for output surface sampling")
    p.add_argument("--out_dir", type=str, default="out", help="Output directory")
    p.add_argument("--demo", action="store_true", help="Run synthetic demo if no --in provided")
    p.add_argument("--downsample", type=float, default=None, help="Random downsample fraction (0<frac<=1)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--viz", action="store_true", help="Save interactive HTML visualization")
    p.add_argument("--viz_points", type=int, default=20000, help="Max number of input points in viz")
    p.add_argument("--viz_residuals", action="store_true", help="Also render residual surface (slow on big data)")
    return p.parse_args()


# ==========================
# MAIN
# ==========================

def main():
    args = parse_args()

    if args.inp is None and not args.demo:
        print("Usage examples:")
        print("  python main.py --in data.ply --nx 36 --ny 30 --kx 3 --ky 3 --lambda 3e-4 --reg laplacian --knots quantile --robust --density_weights --grid 250 --out_dir out --viz")
        print("  python main.py --demo --nx 30 --ny 30 --kx 3 --ky 3 --lambda 1e-3 --reg identity --grid 200 --out_dir out")
        sys.exit(2)

    os.makedirs(args.out_dir, exist_ok=True)

    # Load data
    if args.inp is not None:
        print(f"[info] Loading PLY: {args.inp}")
        pts = load_ply_vertices(args.inp)
    else:
        print("[info] Generating demo data...")
        np.random.seed(args.seed)
        N = 10000
        x = np.random.rand(N); y = np.random.rand(N)
        z = 0.7 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.02) + \
            0.2 * np.sin(6 * math.pi * x) * np.sin(6 * math.pi * y) + \
            np.random.normal(0.0, 0.01, size=N)
        pts = np.stack([x, y, z], axis=1)

    N0 = pts.shape[0]
    print(f"[info] Loaded {N0} points.")

    # Downsample (optional)
    if args.downsample is not None and 0.0 < float(args.downsample) <= 1.0:
        rng = np.random.default_rng(args.seed)
        mask = rng.random(N0) < float(args.downsample)
        pts = pts[mask]
        print(f"[info] Downsampled: {pts.shape[0]} points kept (fraction={args.downsample}).")

    x = pts[:, 0]; y = pts[:, 1]; z = pts[:, 2]

    # Normalize to [0,1]
    try:
        u, x_min, x_max = normalize_to_unit_interval(x)
        v, y_min, y_max = normalize_to_unit_interval(y)
    except ValueError as e:
        print(f"[error] Normalization failed: {e}")
        sys.exit(1)

    nx, ny = int(args.nx), int(args.ny)
    kx, ky = int(args.kx), int(args.ky)
    lam = float(args.lam)
    reg_kind = str(args.reg)
    knot_strategy = str(args.knots)

    if nx <= kx or ny <= ky:
        print("[error] nx > kx and ny > ky are required.")
        sys.exit(1)

    # Underdetermined safety
    M = nx * ny
    if M >= u.shape[0] and lam < 1e-2:
        print(f"[warn] Underdetermined (unknowns={M} >= samples={u.shape[0]}). Increasing lambda to 1e-1.")
        lam = 1e-1

    # Knots
    if knot_strategy == "uniform":
        U = open_uniform_knots(nx, kx)
        V = open_uniform_knots(ny, ky)
    else:
        U = quantile_knots(nx, kx, u)
        V = quantile_knots(ny, ky, v)

    # Design
    t0 = time.time()
    Phi = assemble_design_matrix(u, v, nx, ny, kx, ky, U, V)
    print(f"[info] Assembled Phi: shape={Phi.shape}, nnz={Phi.nnz}, time={time.time()-t0:.3f}s")

    # Regularizer
    R = build_regularizer(reg_kind, nx, ny, alpha=1.0)

    # Optional density weights
    base_w = np.ones_like(z)
    if args.density_weights:
        base_w = density_weights(x, y, k=8)

    # Solve
    try:
        if args.robust:
            c = solve_lsq_irls(Phi, z, lam, R, base_weights=base_w)
        elif args.density_weights:
            c = solve_lsq_weighted(Phi, z, lam, R, base_w)
        else:
            c = solve_lsq(Phi, z, lam, R)
    except Exception as e:
        print(f"[error] Solver failed: {e}")
        sys.exit(1)

    # Predict & metrics
    z_hat = predict(Phi, c)
    m = compute_metrics(z, z_hat)

    # Report
    print("------- Fit summary -------")
    print(f"N={u.shape[0]}, nx={nx}, ny={ny}, kx={kx}, ky={ky}, lambda={lam}, reg={reg_kind}, "
          f"knots={knot_strategy}, robust={args.robust}, density={args.density_weights}")
    for k, v in m.items():
        print(f"{k}: {v:.6f}")

    # Save metrics/model
    save_metrics(args.out_dir, m)
    save_model_json(args.out_dir, nx, ny, kx, ky, lam, reg_kind, U, V, c, x_min, x_max, y_min, y_max,
                    knot_strategy, args.robust, args.density_weights)

    # Sample regular grid & save PLY
    grid = max(int(args.grid), 50)
    Xg, Yg, Zg = sample_surface(nx, ny, kx, ky, U, V, c, grid, x_min, x_max, y_min, y_max)
    save_grid_ply(os.path.join(args.out_dir, "surface_grid.ply"), Xg, Yg, Zg)
    print(f"[info] Saved: model.json, metrics.json/txt, surface_grid.ply in '{args.out_dir}'")

    # Visualization (optional)
    if args.viz:
        if not _HAS_PLOTLY:
            print("[error] --viz requested but plotly is not installed. pip install plotly")
        else:
            residual_grid = None
            if args.viz_residuals and (grid * grid) <= 40000 and u.shape[0] <= 500000:
                # грубая NN-оценка истины на сетке (не точная, но наглядная)
                try:
                    if _HAS_SKLEARN:
                        XY = np.stack([x, y], axis=1)
                        Ztrue = z
                        from sklearn.neighbors import NearestNeighbors
                        nbrs = NearestNeighbors(n_neighbors=1).fit(XY)
                        pts_grid = np.stack([Xg.reshape(-1), Yg.reshape(-1)], axis=1)
                        dist, idx = nbrs.kneighbors(pts_grid)
                        Znn = Ztrue[idx[:,0]].reshape(grid, grid)
                        residual_grid = Znn - Zg
                    else:
                        print("[warn] scikit-learn not installed -> skipping residuals surface.")
                except Exception as e:
                    print(f"[warn] Residual surface estimation failed: {e}")

            html = save_visualization_html(args.out_dir, Xg, Yg, Zg, x, y, z,
                                           title="B-spline Surface Fit",
                                           max_points=int(args.viz_points),
                                           residual_grid=residual_grid)
            print(f"[info] Visualization saved to: {html}")

    print("[done]")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[info] Interrupted by user.")
        sys.exit(130)
