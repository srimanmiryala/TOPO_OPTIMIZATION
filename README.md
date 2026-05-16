# ResU-Net Surrogate for 2D Topology Optimization

This project builds a generalized surrogate model that predicts optimal 2D material layouts from boundary conditions. The surrogate uses a ResU-Net so skip connections preserve high-frequency spatial data (supports and load localization) while residual blocks reduce vanishing gradients on high-resolution grids.

Important: This AI model is a surrogate. It proposes a topology. A physics solver (FEA) provides proof. Do not treat predictions as flight-ready without verification.

## Domain mapping
- Coordinate system: 2D Cartesian grid (x, y)
- Inputs are encoded as a 4-channel tensor [Fx, Fy, Ux, Uy]
  - Fixed support: Ux=1, Uy=1 at a pixel
  - Roller support: lock one axis only (Ux=1 or Uy=1)
  - Loads are vectors (Fx, Fy) at pixel coordinates
- Output is a density field in [0, 1]. Post-process with a sigmoid and threshold (default 0.5).

## Quick start
### 1) Install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2) Generate training data (SIMP)
```powershell
python -m src.data.generate_dataset --out data\dataset_40.npz --samples 100 --nelx 40 --nely 40 --volfrac 0.4 --iters 100
```

### 3) Train the ResU-Net
```powershell
python -m src.training.train --data data\dataset_40.npz --epochs 50 --batch 8 --save-dir checkpoints --run-name resunet_40 --amp
```

### 4) Run inference
```powershell
python -m src.inference.infer --weights checkpoints\resunet_40_best.pt --bc-json examples\bc.json --out outputs\pred.png --close
```

## Notes on physics
- Fixed supports lock both translations: Ux=0, Uy=0 in the FEM solver
- Roller supports lock one axis (Ux=0 or Uy=0)
- Minimizing compliance is the objective. The SIMP solver is used to generate ground truth.

If you need to extend physics-aware losses, integrate a differentiable compliance term or a local FEA layer. The training script includes volume fraction and total variation regularizers plus a gap-closing penalty and an optional FEA compliance evaluation loop.

## Structure
- src/data/simp_solver.py: 2D SIMP solver for ground truth generation
- src/data/generate_dataset.py: dataset generator
- src/data/npz_dataset.py: folder-based dataset loader
- src/models/resunet.py: ResU-Net model
- src/training/train.py: training loop
- src/inference/infer.py: inference and visualization
- src/utils/bc_utils.py: boundary condition utilities

## Warning
Always verify AI outputs with a solver. The surrogate provides a proposal, not proof.
