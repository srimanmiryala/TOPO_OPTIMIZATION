from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.models.resunet import ResUNet
from src.utils.bc_utils import build_bc_tensor, load_bc_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--bc-json", required=True, help="Boundary condition json")
    parser.add_argument("--out", required=True, help="Output image path")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threshold-auto", action="store_true", help="Use Otsu threshold")
    parser.add_argument("--output-density", action="store_true", help="Save grayscale density output")
    parser.add_argument("--prob-blur", type=float, default=0.0, help="Gaussian blur sigma")
    parser.add_argument("--clean", action="store_true", help="Remove small islands and holes")
    parser.add_argument("--min-size", type=int, default=48)
    parser.add_argument("--min-hole", type=int, default=48)
    parser.add_argument("--open", action="store_true", help="Apply binary opening to smooth spikes")
    parser.add_argument("--open-radius", type=int, default=1)
    parser.add_argument("--close", action="store_true", help="Apply binary closing to fill gaps")
    parser.add_argument("--close-radius", type=int, default=2)
    parser.add_argument("--keep-largest", action="store_true", help="Keep largest connected component")
    parser.add_argument("--refine-steps", type=int, default=0, help="Run SIMP refinement steps")
    parser.add_argument("--refine-rmin", type=float, default=1.5)
    parser.add_argument("--refine-penal", type=float, default=3.0)
    parser.add_argument("--refine-move", type=float, default=0.2)
    parser.add_argument("--save-prob", default="", help="Optional probability image path")
    args = parser.parse_args()

    bc = load_bc_json(args.bc_json)
    nelx = int(bc.get("nelx", 128))
    nely = int(bc.get("nely", 128))
    loads = bc.get("loads", [])
    fixed = [(int(p["x"]), int(p["y"])) for p in bc.get("fixed", [])]
    rollers = bc.get("rollers", [])
    volfrac = float(bc.get("volfrac", 0.4))

    inp = build_bc_tensor(nelx, nely, loads, fixed, rollers)
    x = torch.from_numpy(inp[None, ...]).float()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device)
    base = int(ckpt.get("base", 32))

    model = ResUNet(in_ch=4, out_ch=1, base=base).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(x.to(device))
        prob = torch.sigmoid(logits).cpu().numpy()[0, 0]

    if args.refine_steps > 0:
        try:
            from src.data.simp_solver import run_simp
        except Exception as exc:
            raise RuntimeError("SIMP refinement requires SciPy and its dependencies.") from exc

        density, _ = run_simp(
            nelx=nelx,
            nely=nely,
            loads=loads,
            fixed=fixed,
            rollers=rollers,
            x_init=prob,
            volfrac=volfrac,
            penal=args.refine_penal,
            rmin=args.refine_rmin,
            n_iter=args.refine_steps,
            move=args.refine_move,
            verbose=False,
        )
        prob = density.astype(np.float32)

    if args.output_density:
        output = np.clip(prob, 0.0, 1.0)
    else:
        if args.prob_blur > 0:
            from skimage.filters import gaussian

            prob = gaussian(prob, sigma=args.prob_blur, preserve_range=True)

        if args.threshold_auto:
            from skimage.filters import threshold_otsu

            threshold = float(threshold_otsu(prob))
        else:
            threshold = float(args.threshold)

        mask = prob >= threshold
        if args.clean:
            from skimage.morphology import remove_small_holes, remove_small_objects

            mask = remove_small_objects(mask, min_size=args.min_size)
            mask = remove_small_holes(mask, area_threshold=args.min_hole)

        if args.open:
            from skimage.morphology import binary_opening, disk

            mask = binary_opening(mask, disk(args.open_radius))

        if args.close:
            from skimage.morphology import binary_closing, disk

            mask = binary_closing(mask, disk(args.close_radius))

        if args.keep_largest:
            from skimage.measure import label

            labels = label(mask)
            if labels.max() > 0:
                counts = np.bincount(labels.ravel())
                counts[0] = 0
                mask = labels == int(counts.argmax())
        output = mask

    plt.figure(figsize=(4, 4))
    plt.imshow(output, cmap="gray", vmin=0.0, vmax=1.0)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"Saved output to {args.out}")

    if args.save_prob:
        plt.figure(figsize=(4, 4))
        plt.imshow(prob, cmap="viridis")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(args.save_prob, dpi=200)
        print(f"Saved probability map to {args.save_prob}")


if __name__ == "__main__":
    main()
