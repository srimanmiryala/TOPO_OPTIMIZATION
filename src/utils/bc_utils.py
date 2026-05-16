from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def pixel_to_node_index(x: int, y: int, nelx: int, nely: int) -> int:
    """Map pixel coordinates to the nearest FEM node index."""
    x = _clamp_int(x, 0, nelx)
    y = _clamp_int(y, 0, nely)
    nnx = nelx + 1
    return y * nnx + x


def build_bc_tensor(
    nelx: int,
    nely: int,
    loads: List[Dict],
    fixed: List[Tuple[int, int]],
    rollers: List[Dict],
) -> np.ndarray:
    """Return 4-channel tensor [Fx, Fy, Ux, Uy] with shape (4, nely, nelx)."""
    fx = np.zeros((nely, nelx), dtype=np.float32)
    fy = np.zeros((nely, nelx), dtype=np.float32)
    ux = np.zeros((nely, nelx), dtype=np.float32)
    uy = np.zeros((nely, nelx), dtype=np.float32)

    for load in loads:
        x = _clamp_int(load["x"], 0, nelx - 1)
        y = _clamp_int(load["y"], 0, nely - 1)
        fx[y, x] += float(load.get("fx", 0.0))
        fy[y, x] += float(load.get("fy", 0.0))

    for x, y in fixed:
        x = _clamp_int(x, 0, nelx - 1)
        y = _clamp_int(y, 0, nely - 1)
        ux[y, x] = 1.0
        uy[y, x] = 1.0

    for roller in rollers:
        x = _clamp_int(roller["x"], 0, nelx - 1)
        y = _clamp_int(roller["y"], 0, nely - 1)
        axis = roller.get("axis", "y")
        if axis == "x":
            ux[y, x] = 1.0
        elif axis == "y":
            uy[y, x] = 1.0

    return np.stack([fx, fy, ux, uy], axis=0)


def build_load_vector(nelx: int, nely: int, loads: List[Dict]) -> np.ndarray:
    ndof = 2 * (nelx + 1) * (nely + 1)
    f = np.zeros(ndof, dtype=np.float64)
    for load in loads:
        node = pixel_to_node_index(load["x"], load["y"], nelx, nely)
        f[2 * node] += float(load.get("fx", 0.0))
        f[2 * node + 1] += float(load.get("fy", 0.0))
    return f


def build_fixed_dofs(
    nelx: int,
    nely: int,
    fixed: List[Tuple[int, int]],
    rollers: List[Dict],
) -> np.ndarray:
    fixed_dofs: List[int] = []
    for x, y in fixed:
        node = pixel_to_node_index(x, y, nelx, nely)
        fixed_dofs.extend([2 * node, 2 * node + 1])

    for roller in rollers:
        node = pixel_to_node_index(roller["x"], roller["y"], nelx, nely)
        axis = roller.get("axis", "y")
        if axis == "x":
            fixed_dofs.append(2 * node)
        elif axis == "y":
            fixed_dofs.append(2 * node + 1)

    if not fixed_dofs:
        return np.array([], dtype=np.int64)

    return np.unique(np.array(fixed_dofs, dtype=np.int64))


def _tensor_dims(bc_tensor: np.ndarray) -> tuple[int, int]:
    if bc_tensor.ndim != 3 or bc_tensor.shape[0] != 4:
        raise ValueError("bc_tensor must have shape (4, nely, nelx)")
    _, nely, nelx = bc_tensor.shape
    return int(nelx), int(nely)


def build_load_vector_from_tensor(bc_tensor: np.ndarray, load_tol: float = 1e-8) -> np.ndarray:
    nelx, nely = _tensor_dims(bc_tensor)
    fx = bc_tensor[0]
    fy = bc_tensor[1]
    ndof = 2 * (nelx + 1) * (nely + 1)
    f = np.zeros(ndof, dtype=np.float64)

    mask = (np.abs(fx) + np.abs(fy)) > load_tol
    ys, xs = np.nonzero(mask)
    for x, y in zip(xs, ys):
        node = pixel_to_node_index(int(x), int(y), nelx, nely)
        f[2 * node] += float(fx[y, x])
        f[2 * node + 1] += float(fy[y, x])

    return f


def build_fixed_dofs_from_tensor(
    bc_tensor: np.ndarray,
    ux_threshold: float = 0.5,
    uy_threshold: float = 0.5,
) -> np.ndarray:
    nelx, nely = _tensor_dims(bc_tensor)
    ux = bc_tensor[2]
    uy = bc_tensor[3]

    fixed_dofs: List[int] = []
    ux_mask = ux >= ux_threshold
    uy_mask = uy >= uy_threshold

    ys, xs = np.nonzero(ux_mask)
    for x, y in zip(xs, ys):
        node = pixel_to_node_index(int(x), int(y), nelx, nely)
        fixed_dofs.append(2 * node)

    ys, xs = np.nonzero(uy_mask)
    for x, y in zip(xs, ys):
        node = pixel_to_node_index(int(x), int(y), nelx, nely)
        fixed_dofs.append(2 * node + 1)

    if not fixed_dofs:
        return np.array([], dtype=np.int64)

    return np.unique(np.array(fixed_dofs, dtype=np.int64))


def load_bc_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
