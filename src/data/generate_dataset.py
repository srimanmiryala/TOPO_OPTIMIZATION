from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.data.simp_solver import run_simp
from src.utils.bc_utils import build_bc_tensor


EDGE_OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}


def _edge_point(rng: np.random.Generator, edge: str, nelx: int, nely: int) -> Tuple[int, int]:
    if edge == "left":
        return 0, int(rng.integers(0, nely))
    if edge == "right":
        return nelx - 1, int(rng.integers(0, nely))
    if edge == "top":
        return int(rng.integers(0, nelx)), nely - 1
    if edge == "bottom":
        return int(rng.integers(0, nelx)), 0
    raise ValueError(f"Unknown edge: {edge}")


def _edge_axis(edge: str) -> str:
    return "y" if edge in {"top", "bottom"} else "x"


def random_bc(
    rng: np.random.Generator,
    nelx: int,
    nely: int,
    min_fixed: int = 1,
    max_fixed: int = 2,
    min_rollers: int = 1,
    max_rollers: int = 2,
    min_loads: int = 1,
    max_loads: int = 3,
    load_scale: float = 1.0,
) -> Tuple[List[Dict], List[Tuple[int, int]], List[Dict]]:
    edges = ["left", "right", "top", "bottom"]
    fixed_edge = rng.choice(edges)
    roller_edge = rng.choice([e for e in edges if e != fixed_edge])
    load_edge = EDGE_OPPOSITE.get(fixed_edge, "right")

    fixed = []
    fixed_count = int(rng.integers(min_fixed, max_fixed + 1))
    for _ in range(fixed_count):
        fixed.append(_edge_point(rng, fixed_edge, nelx, nely))

    rollers = []
    roller_count = int(rng.integers(min_rollers, max_rollers + 1))
    for _ in range(roller_count):
        x, y = _edge_point(rng, roller_edge, nelx, nely)
        rollers.append({"x": x, "y": y, "axis": _edge_axis(roller_edge)})

    bias = {
        "left": (1.0, 0.0),
        "right": (-1.0, 0.0),
        "top": (0.0, -1.0),
        "bottom": (0.0, 1.0),
    }[load_edge]

    loads = []
    load_count = int(rng.integers(min_loads, max_loads + 1))
    for _ in range(load_count):
        x, y = _edge_point(rng, load_edge, nelx, nely)
        fx = float(load_scale * (bias[0] + rng.normal(scale=0.3)))
        fy = float(load_scale * (bias[1] + rng.normal(scale=0.3)))
        loads.append({"x": x, "y": y, "fx": fx, "fy": fy})

    return loads, fixed, rollers


def generate_dataset(
    samples: int,
    nelx: int,
    nely: int,
    volfrac: float,
    iters: int,
    seed: int,
    out_dir: Path | None = None,
    start_idx: int = 0,
    min_fixed: int = 1,
    max_fixed: int = 2,
    min_rollers: int = 1,
    max_rollers: int = 2,
    min_loads: int = 1,
    max_loads: int = 3,
    load_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    inputs = []
    targets = []

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(samples):
        global_idx = start_idx + idx
        loads, fixed, rollers = random_bc(
            rng,
            nelx,
            nely,
            min_fixed=min_fixed,
            max_fixed=max_fixed,
            min_rollers=min_rollers,
            max_rollers=max_rollers,
            min_loads=min_loads,
            max_loads=max_loads,
            load_scale=load_scale,
        )
        try:
            density, _ = run_simp(
                nelx=nelx,
                nely=nely,
                loads=loads,
                fixed=fixed,
                rollers=rollers,
                volfrac=volfrac,
                n_iter=iters,
                verbose=False,
            )
        except Exception as exc:
            print(f"Skipping sample {idx}: {exc}")
            continue

        bc = build_bc_tensor(nelx, nely, loads, fixed, rollers)
        inputs.append(bc)
        targets.append(density[None, ...])
        print(f"sample {global_idx + 1} done")

        if out_dir is not None:
            sample_path = out_dir / f"{global_idx:06d}.npz"
            np.savez(
                sample_path,
                inputs=bc.astype(np.float32),
                targets=density[None, ...].astype(np.float32),
                nelx=nelx,
                nely=nely,
                volfrac=volfrac,
            )

    if not inputs:
        raise RuntimeError("No samples were generated. Check boundary conditions.")

    return np.stack(inputs, axis=0), np.stack(targets, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="", help="Output .npz path")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--nelx", type=int, default=128)
    parser.add_argument("--nely", type=int, default=128)
    parser.add_argument("--volfrac", type=float, default=0.4)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", help="Directory to save per-sample npz files")
    parser.add_argument("--start-idx", type=int, default=0, help="Starting index for per-sample files")
    parser.add_argument("--min-fixed", type=int, default=1)
    parser.add_argument("--max-fixed", type=int, default=2)
    parser.add_argument("--min-rollers", type=int, default=1)
    parser.add_argument("--max-rollers", type=int, default=2)
    parser.add_argument("--min-loads", type=int, default=1)
    parser.add_argument("--max-loads", type=int, default=3)
    parser.add_argument("--load-scale", type=float, default=1.0)
    args = parser.parse_args()

    if not args.out and not args.out_dir:
        raise SystemExit("Provide --out, --out-dir, or both.")

    out_dir = Path(args.out_dir) if args.out_dir else None

    inputs, targets = generate_dataset(
        samples=args.samples,
        nelx=args.nelx,
        nely=args.nely,
        volfrac=args.volfrac,
        iters=args.iters,
        seed=args.seed,
        out_dir=out_dir,
        start_idx=args.start_idx,
        min_fixed=args.min_fixed,
        max_fixed=args.max_fixed,
        min_rollers=args.min_rollers,
        max_rollers=args.max_rollers,
        min_loads=args.min_loads,
        max_loads=args.max_loads,
        load_scale=args.load_scale,
    )

    if args.out:
        np.savez(
            args.out,
            inputs=inputs.astype(np.float32),
            targets=targets.astype(np.float32),
            nelx=args.nelx,
            nely=args.nely,
            volfrac=args.volfrac,
        )
        print(f"Saved dataset to {args.out}")


if __name__ == "__main__":
    main()
