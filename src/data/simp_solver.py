from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from src.utils.bc_utils import (
    build_fixed_dofs,
    build_fixed_dofs_from_tensor,
    build_load_vector,
    build_load_vector_from_tensor,
)


def element_stiffness(E: float, nu: float) -> np.ndarray:
    """Compute a 4-node quad element stiffness matrix for plane stress."""
    # Node coordinates for a unit square element
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    gauss = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]

    D = (E / (1.0 - nu**2)) * np.array(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]],
        dtype=np.float64,
    )

    ke = np.zeros((8, 8), dtype=np.float64)
    for xi in gauss:
        for eta in gauss:
            dN_dxi = 0.25 * np.array(
                [-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)]
            )
            dN_deta = 0.25 * np.array(
                [-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)]
            )

            J = np.array(
                [
                    [dN_dxi @ xy[:, 0], dN_dxi @ xy[:, 1]],
                    [dN_deta @ xy[:, 0], dN_deta @ xy[:, 1]],
                ],
                dtype=np.float64,
            )
            detJ = np.linalg.det(J)
            invJ = np.linalg.inv(J)
            dN_dx = invJ[0, 0] * dN_dxi + invJ[0, 1] * dN_deta
            dN_dy = invJ[1, 0] * dN_dxi + invJ[1, 1] * dN_deta

            B = np.zeros((3, 8), dtype=np.float64)
            for i in range(4):
                B[0, 2 * i] = dN_dx[i]
                B[1, 2 * i + 1] = dN_dy[i]
                B[2, 2 * i] = dN_dy[i]
                B[2, 2 * i + 1] = dN_dx[i]

            ke += B.T @ D @ B * detJ

    return ke


def _prepare_filter(nelx: int, nely: int, rmin: float) -> Tuple[coo_matrix, np.ndarray]:
    nel = nelx * nely
    rows = []
    cols = []
    vals = []

    for y in range(nely):
        for x in range(nelx):
            row = y * nelx + x
            y0 = int(max(y - np.floor(rmin), 0))
            y1 = int(min(y + np.floor(rmin), nely - 1))
            x0 = int(max(x - np.floor(rmin), 0))
            x1 = int(min(x + np.floor(rmin), nelx - 1))
            for yy in range(y0, y1 + 1):
                for xx in range(x0, x1 + 1):
                    col = yy * nelx + xx
                    dist = np.sqrt((x - xx) ** 2 + (y - yy) ** 2)
                    weight = max(0.0, rmin - dist)
                    if weight > 0.0:
                        rows.append(row)
                        cols.append(col)
                        vals.append(weight)

    h = coo_matrix((vals, (rows, cols)), shape=(nel, nel))
    hs = np.array(h.sum(axis=1)).reshape(-1)
    return h, hs


def _build_edof(nelx: int, nely: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nnx = nelx + 1
    nny = nely + 1
    node_ids = np.arange(nnx * nny).reshape(nny, nnx)
    edof_mat = np.zeros((nelx * nely, 8), dtype=np.int64)
    index = 0
    for y in range(nely):
        for x in range(nelx):
            n1 = node_ids[y, x]
            n2 = node_ids[y, x + 1]
            n3 = node_ids[y + 1, x + 1]
            n4 = node_ids[y + 1, x]
            edof_mat[index, :] = np.array(
                [
                    2 * n1,
                    2 * n1 + 1,
                    2 * n2,
                    2 * n2 + 1,
                    2 * n3,
                    2 * n3 + 1,
                    2 * n4,
                    2 * n4 + 1,
                ]
            )
            index += 1

    iK = np.repeat(edof_mat, 8, axis=1).ravel()
    jK = np.tile(edof_mat, (1, 8)).ravel()
    return edof_mat, iK, jK


def compute_compliance(
    density: np.ndarray,
    bc_tensor: np.ndarray,
    penal: float = 3.0,
    Emax: float = 1.0,
    Emin: float = 1e-9,
    nu: float = 0.3,
) -> float:
    """Compute compliance for a given density and BC tensor (no optimization)."""
    if density.ndim != 2:
        raise ValueError("density must be 2D (nely, nelx)")

    nely, nelx = density.shape
    ke = element_stiffness(Emax, nu)
    edof_mat, iK, jK = _build_edof(nelx, nely)

    ndof = 2 * (nelx + 1) * (nely + 1)
    f = build_load_vector_from_tensor(bc_tensor)
    fixed_dofs = build_fixed_dofs_from_tensor(bc_tensor)
    all_dofs = np.arange(ndof)
    if fixed_dofs.size == 0:
        raise ValueError("No fixed degrees of freedom were defined.")
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs)

    x = density.reshape(-1)
    x_penal = Emin + (x**penal) * (Emax - Emin)
    sK = (ke.ravel()[None, :] * x_penal[:, None]).ravel()
    K = coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()

    u = np.zeros(ndof, dtype=np.float64)
    Kff = K[free_dofs, :][:, free_dofs]
    ff = f[free_dofs]
    u[free_dofs] = spsolve(Kff, ff)

    u_e = u[edof_mat]
    ce = np.sum((u_e @ ke) * u_e, axis=1)
    return float((x_penal * ce).sum())


def run_simp(
    nelx: int,
    nely: int,
    loads: List[Dict],
    fixed: List[Tuple[int, int]],
    rollers: List[Dict],
    x_init: np.ndarray | None = None,
    volfrac: float = 0.4,
    penal: float = 3.0,
    rmin: float = 1.5,
    n_iter: int = 50,
    Emax: float = 1.0,
    Emin: float = 1e-9,
    nu: float = 0.3,
    move: float = 0.2,
    verbose: bool = False,
) -> Tuple[np.ndarray, List[Dict]]:
    """Run SIMP optimization and return density field and iteration history."""
    ke = element_stiffness(Emax, nu)
    nel = nelx * nely

    ndof = 2 * (nelx + 1) * (nely + 1)
    edof_mat, iK, jK = _build_edof(nelx, nely)

    f = build_load_vector(nelx, nely, loads)
    fixed_dofs = build_fixed_dofs(nelx, nely, fixed, rollers)
    all_dofs = np.arange(ndof)
    if fixed_dofs.size == 0:
        raise ValueError("No fixed degrees of freedom were defined.")
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs)

    if x_init is None:
        x = volfrac * np.ones(nel, dtype=np.float64)
    else:
        x = np.asarray(x_init, dtype=np.float64).reshape(-1)
        x = np.clip(x, 0.0, 1.0)
        mean = float(x.mean())
        if mean > 1e-8:
            x = x * (volfrac / mean)
        else:
            x = volfrac * np.ones(nel, dtype=np.float64)
        x = np.clip(x, 0.0, 1.0)
    h, hs = _prepare_filter(nelx, nely, rmin)

    history: List[Dict] = []
    for it in range(n_iter):
        x_penal = Emin + (x**penal) * (Emax - Emin)
        sK = (ke.ravel()[None, :] * x_penal[:, None]).ravel()
        K = coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()

        u = np.zeros(ndof, dtype=np.float64)
        Kff = K[free_dofs, :][:, free_dofs]
        ff = f[free_dofs]
        u[free_dofs] = spsolve(Kff, ff)

        u_e = u[edof_mat]
        ce = np.sum((u_e @ ke) * u_e, axis=1)
        c = (x_penal * ce).sum()

        dc = -penal * (Emax - Emin) * (x ** (penal - 1.0)) * ce

        xdc = x * dc
        dc = (h @ xdc) / (hs * np.maximum(1e-8, x))

        l1 = 0.0
        l2 = 1e9
        for _ in range(60):
            lmid = 0.5 * (l1 + l2)
            x_new = np.maximum(
                0.0,
                np.maximum(
                    x - move,
                    np.minimum(
                        1.0,
                        np.minimum(x + move, x * np.sqrt(-dc / lmid)),
                    ),
                ),
            )
            if x_new.mean() - volfrac > 0:
                l1 = lmid
            else:
                l2 = lmid
            if (l2 - l1) / (l1 + l2 + 1e-9) < 1e-3:
                break

        x = x_new

        if verbose:
            print(f"iter={it + 1:03d} compliance={c:.4e} vol={x.mean():.3f}")

        history.append({"iter": it + 1, "compliance": float(c), "vol": float(x.mean())})

    density = x.reshape(nely, nelx)
    return density, history
