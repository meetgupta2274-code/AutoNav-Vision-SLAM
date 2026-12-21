"""Non-linear least-squares: bundle adjustment and pose-only optimisation.

Both minimise the reprojection error, weighted by the keypoint's pyramid
level (sigma^2 = scale_factor^(2*octave)), with a Huber robust loss so that a
few wrong matches cannot pull the solution away.

Poses are updated with a left perturbation ``T <- exp(delta) @ T`` where
``delta = (omega, rho)`` (rotation, translation). For a camera-frame point
``Xc = R X + t`` this gives the classic analytic Jacobians:

    dXc/d(omega) = -[Xc]_x      dXc/d(rho) = I      dXc/dX = R
    du/dXc = [fx/z, 0, -fx x/z^2]   dv/dXc = [0, fy/z, -fy y/z^2]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

from .geometry import CHI2_2DOF, make_pose, reprojection_error_sq

HUBER_K = float(np.sqrt(CHI2_2DOF))


def _exp_left(delta: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a small SE(3) perturbation on the left (first-order translation).

    The rotation is rebuilt through scipy's Rotation, which keeps it exactly orthonormal.
    """
    dR = Rotation.from_rotvec(delta[:3])
    R = (dR * Rotation.from_matrix(T[:3, :3])).as_matrix()
    return make_pose(R, dR.apply(T[:3, 3]) + delta[3:6])


def _proj_jacobian(K: np.ndarray, Xc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Projection, depth and d(uv)/d(Xc) (N,2,3) for camera-frame points."""
    fx, fy = K[0, 0], K[1, 1]
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    zs = np.where(z > 1e-6, z, 1e-6)
    iz = 1.0 / zs
    uv = np.c_[fx * x * iz + K[0, 2], fy * y * iz + K[1, 2]]
    J = np.zeros((len(Xc), 2, 3))
    J[:, 0, 0] = fx * iz
    J[:, 0, 2] = -fx * x * iz * iz
    J[:, 1, 1] = fy * iz
    J[:, 1, 2] = -fy * y * iz * iz
    return uv, z, J


def _pose_jacobian(Jp: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    """d(uv)/d(delta) (N,2,6) from d(uv)/d(Xc) and the camera-frame points."""
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    neg_skew = np.zeros((len(Xc), 3, 3))  # -[Xc]_x
    neg_skew[:, 0, 1], neg_skew[:, 0, 2] = z, -y
    neg_skew[:, 1, 0], neg_skew[:, 1, 2] = -z, x
    neg_skew[:, 2, 0], neg_skew[:, 2, 1] = y, -x
    return np.concatenate([Jp @ neg_skew, Jp], axis=2)


# --------------------------------------------------------------------- pose only
def optimize_pose(
    K: np.ndarray,
    T_cw: np.ndarray,
    X: np.ndarray,
    uv: np.ndarray,
    sigma2: np.ndarray,
    rounds: int = 4,
    iterations: int = 10,
    min_inliers: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine one camera pose from 3-D/2-D matches. Returns (T_cw, inlier mask).

    Robust Levenberg-Marquardt (iteratively re-weighted with Huber weights),
    repeated over a few rounds that re-classify outliers like ORB-SLAM does.
    """
    n = len(X)
    if n < 4:
        return T_cw, np.zeros(n, dtype=bool)
    inliers = np.ones(n, dtype=bool)
    info = 1.0 / sigma2
    T = T_cw.copy()
    for _ in range(rounds):
        idx = np.flatnonzero(inliers)
        if len(idx) < min_inliers:
            break
        Xi, uvi, wi = X[idx], uv[idx], info[idx]
        lam = 1e-3
        cost = _pose_cost(K, T, Xi, uvi, wi)
        for _ in range(iterations):
            Xc = Xi @ T[:3, :3].T + T[:3, 3]
            proj, _, Jp = _proj_jacobian(K, Xc)
            J = _pose_jacobian(Jp, Xc).reshape(-1, 6)  # (2N,6)
            r = proj - uvi  # (N,2)
            chi = np.sqrt(np.sum(r * r, axis=1) * wi)
            w = np.repeat(wi * np.where(chi <= HUBER_K, 1.0, HUBER_K / np.maximum(chi, 1e-12)), 2)
            Jw = J * w[:, None]
            H = Jw.T @ J
            g = Jw.T @ r.ravel()
            prev_cost = cost
            accepted = False
            for _ in range(5):
                try:
                    delta = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                T_new = _exp_left(delta, T)
                new_cost = _pose_cost(K, T_new, Xi, uvi, wi)
                if new_cost < cost:
                    T, cost, lam = T_new, new_cost, max(lam / 10, 1e-7)
                    accepted = True
                    break
                lam *= 10
            if not accepted or (prev_cost - cost) < 1e-6 * prev_cost:
                break
        err2, depth = reprojection_error_sq(K, T, X, uv)
        inliers = (err2 * info < CHI2_2DOF) & (depth > 0)
    return T, inliers


def _pose_cost(K: np.ndarray, T: np.ndarray, X: np.ndarray, uv: np.ndarray, w: np.ndarray) -> float:
    Xc = X @ T[:3, :3].T + T[:3, 3]
    z = Xc[:, 2]
    zs = np.where(z > 1e-6, z, 1e-6)
    proj = np.c_[K[0, 0] * Xc[:, 0] / zs + K[0, 2], K[1, 1] * Xc[:, 1] / zs + K[1, 2]]
    chi2 = np.sum((proj - uv) ** 2, axis=1) * w
    chi = np.sqrt(chi2)
    huber = np.where(chi <= HUBER_K, chi2, 2 * HUBER_K * chi - HUBER_K**2)
    return float(huber.sum() + 1e6 * np.count_nonzero(z <= 1e-6))


# ------------------------------------------------------------ bundle adjustment
@dataclass
class BAProblem:
    poses: np.ndarray  # (C,4,4) T_cw of every keyframe taking part
    fixed: np.ndarray  # (C,) bool, True = pose is held constant
    points: np.ndarray  # (P,3)
    cam_idx: np.ndarray  # (M,) camera index of each observation
    pt_idx: np.ndarray  # (M,) point index of each observation
    uv: np.ndarray  # (M,2) observed (undistorted) pixel
    sigma2: np.ndarray  # (M,) variance of the keypoint's level


@dataclass
class BAResult:
    poses: np.ndarray
    points: np.ndarray
    chi2: np.ndarray  # (M,) normalised squared error per observation
    depth: np.ndarray  # (M,) depth of each observation after optimisation
    cost_before: float
    cost_after: float


def _huber_cost(chi2: np.ndarray, behind: np.ndarray) -> float:
    chi = np.sqrt(chi2)
    rho = np.where(chi <= HUBER_K, chi2, 2 * HUBER_K * chi - HUBER_K**2)
    return float(rho.sum() + 1e6 * np.count_nonzero(behind))


def _inv3(A: np.ndarray) -> np.ndarray:
    """Inverse of many 3x3 matrices (N,3,3) by the adjugate formula.

    np.linalg.inv on thousands of tiny matrices pays LAPACK/thread overhead per
    matrix; this closed form is pure vectorised arithmetic and much faster.
    """
    a, b, c = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
    d, e, f = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
    g, h, i = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]
    co = np.empty_like(A)
    co[:, 0, 0] = e * i - f * h
    co[:, 0, 1] = c * h - b * i
    co[:, 0, 2] = b * f - c * e
    co[:, 1, 0] = f * g - d * i
    co[:, 1, 1] = a * i - c * g
    co[:, 1, 2] = c * d - a * f
    co[:, 2, 0] = d * h - e * g
    co[:, 2, 1] = b * g - a * h
    co[:, 2, 2] = a * e - b * d
    det = a * co[:, 0, 0] + b * co[:, 1, 0] + c * co[:, 2, 0]
    if np.any(np.abs(det) < 1e-300):
        raise np.linalg.LinAlgError("singular 3x3 block")
    return co / det[:, None, None]


def _add_blocks(n: int, idx: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Sum per-observation blocks into per-variable blocks (fast np.add.at)."""
    out = np.zeros((n,) + blocks.shape[1:])
    np.add.at(out, idx, blocks)
    return out


def bundle_adjust(K: np.ndarray, prob: BAProblem, max_iterations: int = 15) -> BAResult:
    """Jointly refine the free keyframe poses and all points.

    Levenberg-Marquardt on the normal equations with Huber re-weighting. The
    point blocks are eliminated with the Schur complement, so only a small
    dense (6 * free keyframes) system is solved per iteration.
    """
    n_pts = len(prob.points)
    var = np.flatnonzero(~prob.fixed)
    n_var = len(var)
    var_map = np.full(len(prob.poses), -1, dtype=np.int64)
    var_map[var] = np.arange(n_var)
    vc = var_map[prob.cam_idx]
    has_var = vc >= 0
    info = 1.0 / prob.sigma2

    poses = prob.poses.copy()
    points = prob.points.copy()

    def evaluate(poses: np.ndarray, points: np.ndarray):
        Rs = poses[prob.cam_idx, :3, :3]
        Xc = np.einsum("nij,nj->ni", Rs, points[prob.pt_idx]) + poses[prob.cam_idx, :3, 3]
        proj, depth, Jp = _proj_jacobian(K, Xc)
        r = proj - prob.uv
        chi2 = np.sum(r * r, axis=1) * info
        return Xc, Rs, proj, depth, Jp, r, chi2

    Xc, Rs, _, depth, Jp, r, chi2 = evaluate(poses, points)
    cost = cost0 = _huber_cost(chi2, depth <= 1e-6)
    lam = 1e-4
    for _ in range(max_iterations):
        chi = np.sqrt(chi2)
        w = info * np.where(chi <= HUBER_K, 1.0, HUBER_K / np.maximum(chi, 1e-12))
        Jx = Jp @ Rs  # (m,2,3) d(uv)/d(point)
        V = _add_blocks(n_pts, prob.pt_idx, np.einsum("n,nai,naj->nij", w, Jx, Jx))
        gp = _add_blocks(n_pts, prob.pt_idx, np.einsum("n,nai,na->ni", w, Jx, r))
        if n_var:
            Jc = _pose_jacobian(Jp[has_var], Xc[has_var])  # (mv,2,6)
            wv, rv = w[has_var], r[has_var]
            U = _add_blocks(n_var, vc[has_var], np.einsum("n,nai,naj->nij", wv, Jc, Jc))
            gc = _add_blocks(n_var, vc[has_var], np.einsum("n,nai,na->ni", wv, Jc, rv))
            Wobs = np.einsum("n,nai,naj->nij", wv, Jc, Jx[has_var])  # (mv,6,3)
            w_rows = (vc[has_var][:, None, None] * 6 + np.arange(6)[None, :, None]).repeat(3, axis=2)
            w_cols = (prob.pt_idx[has_var][:, None, None] * 3 + np.arange(3)[None, None, :]).repeat(6, axis=1)
            W = csr_matrix((Wobs.ravel(), (w_rows.ravel(), w_cols.ravel())), shape=(6 * n_var, 3 * n_pts))

        improved = False
        for _ in range(6):
            Vd = V + lam * (V * np.eye(3)) + 1e-9 * np.eye(3)
            try:
                Vinv = _inv3(Vd)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            if n_var:
                # Schur complement S = U - W V^-1 W^T. W V^-1 is formed per observation
                # (each W block times its point's V^-1), then one sparse product.
                WV = np.einsum("nij,njk->nik", Wobs, Vinv[prob.pt_idx[has_var]])
                WV_s = csr_matrix((WV.ravel(), (w_rows.ravel(), w_cols.ravel())), shape=W.shape)
                Ud = U + lam * (U * np.eye(6))
                S = -(WV_s @ W.T).toarray()
                for i in range(n_var):
                    S[6 * i : 6 * i + 6, 6 * i : 6 * i + 6] += Ud[i]
                WVg = W @ np.einsum("pij,pj->pi", Vinv, gp).ravel()
                rhs = -gc.ravel() + WVg
                try:  # S is symmetric positive definite: Cholesky is fast and stable
                    dc = cho_solve(cho_factor(S + 1e-9 * np.eye(6 * n_var)), rhs)
                except (np.linalg.LinAlgError, ValueError):
                    try:
                        dc = np.linalg.solve(S + 1e-9 * np.eye(6 * n_var), rhs)
                    except np.linalg.LinAlgError:
                        lam *= 10
                        continue
                dp = -np.einsum("pij,pj->pi", Vinv, gp + (W.T @ dc).reshape(n_pts, 3))
                new_poses = poses.copy()
                for i, c in enumerate(var):
                    new_poses[c] = _exp_left(dc[6 * i : 6 * i + 6], poses[c])
            else:
                dp = -np.einsum("pij,pj->pi", Vinv, gp)
                new_poses = poses
            new_points = points + dp
            res = evaluate(new_poses, new_points)
            new_cost = _huber_cost(res[6], res[3] <= 1e-6)
            if new_cost < cost:
                rel = (cost - new_cost) / max(cost, 1e-12)
                poses, points, cost = new_poses, new_points, new_cost
                Xc, Rs, _, depth, Jp, r, chi2 = res
                lam = max(lam / 10, 1e-9)
                improved = True
                break
            lam *= 10
        if not improved or rel < 1e-6:
            break
    return BAResult(poses, points, chi2, depth, cost0, cost)
