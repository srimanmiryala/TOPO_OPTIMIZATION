import json
import os
import subprocess
import sys

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="ResU-Net Topology Optimization", layout="wide")


def _cap_points(points: list[dict], max_points: int) -> list[dict]:
    if len(points) <= max_points:
        return points
    step = max(1, len(points) // max_points)
    capped = points[::step]
    return capped[:max_points]


def _t_shape_preset(nelx: int, nely: int) -> tuple[list[dict], list[dict]]:
    loads = [
        {"x": 0, "y": 0, "fx": 0.0, "fy": -1.0},
        {"x": max(0, nelx - 1), "y": 0, "fx": 0.0, "fy": -1.0},
    ]
    center = nelx // 2
    half_span = max(2, nelx // 8)
    xs = [x for x in range(center - half_span, center + half_span + 1) if 0 <= x < nelx]
    fixed = [{"x": x, "y": max(0, nely - 1)} for x in xs]
    return loads, _cap_points(fixed, 50)


def _l_shape_preset(nelx: int, nely: int) -> tuple[list[dict], list[dict]]:
    loads = [
        {"x": max(0, nelx - 1), "y": 0, "fx": 0.0, "fy": -1.0},
        {"x": max(0, nelx - 1), "y": max(0, nely // 2), "fx": 0.0, "fy": -1.0},
    ]
    ys = [y for y in range(nely) if y >= 0]
    fixed = [{"x": 0, "y": y} for y in ys]
    return loads, _cap_points(fixed, 50)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    :root {
        --bg: #0c1016;
        --panel: #141a24;
        --panel-2: #1b2432;
        --accent: #ff8a2a;
        --accent-2: #ffd166;
        --accent-3: #3dd6a6;
        --accent-4: #57b7ff;
        --text: #e6e9ef;
        --muted: #9aa4b2;
        --border: rgba(255, 255, 255, 0.08);
    }

    .stApp {
        position: relative;
        min-height: 100vh;
        background-color: var(--bg);
        background-image:
            radial-gradient(1200px circle at 12% 8%, #1c2431 0%, #0c1016 55%, #090c11 100%),
            radial-gradient(800px circle at 86% 18%, rgba(87, 183, 255, 0.12) 0%, rgba(12, 16, 22, 0) 55%),
            repeating-linear-gradient(90deg, rgba(255, 255, 255, 0.02) 0, rgba(255, 255, 255, 0.02) 1px, transparent 1px, transparent 80px),
            repeating-linear-gradient(0deg, rgba(255, 255, 255, 0.018) 0, rgba(255, 255, 255, 0.018) 1px, transparent 1px, transparent 80px);
        color: var(--text);
    }

    .stApp::before {
        content: "";
        position: fixed;
        inset: -20% -10% 0 -20%;
        background:
            radial-gradient(420px circle at 20% 20%, rgba(61, 214, 166, 0.18), rgba(12, 16, 22, 0) 60%),
            radial-gradient(420px circle at 85% 30%, rgba(255, 138, 42, 0.22), rgba(12, 16, 22, 0) 65%);
        opacity: 0.6;
        pointer-events: none;
        z-index: 0;
        animation: drift 18s ease-in-out infinite;
    }

    section.main,
    section[data-testid="stSidebar"] {
        position: relative;
        z-index: 1;
    }

    @keyframes drift {
        0% {
            transform: translate3d(0, 0, 0);
        }
        50% {
            transform: translate3d(30px, -20px, 0);
        }
        100% {
            transform: translate3d(0, 0, 0);
        }
    }

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }

    h1, h2, h3, h4 {
        letter-spacing: 0.3px;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111722 0%, #0d121b 100%);
        border-right: 1px solid var(--border);
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p {
        color: var(--text);
    }

    div[data-baseweb="input"],
    div[data-baseweb="select"],
    div[data-baseweb="textarea"],
    div[data-baseweb="slider"] {
        background-color: var(--panel);
        border: 1px solid var(--border);
        border-radius: 14px;
    }

    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea {
        color: var(--text);
        font-family: 'JetBrains Mono', monospace;
    }

    .stButton > button {
        background: linear-gradient(120deg, var(--accent), var(--accent-2));
        color: #111315;
        border: 0;
        border-radius: 16px;
        font-weight: 700;
        padding: 0.65rem 1.6rem;
        box-shadow: 0 8px 24px rgba(255, 138, 42, 0.25);
        transition: transform 120ms ease, box-shadow 120ms ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 12px 30px rgba(255, 138, 42, 0.35);
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.6rem 1.8rem;
        border: 1px solid rgba(255, 255, 255, 0.14);
    }

    .hero::before {
        content: "";
        position: absolute;
        top: -120px;
        right: -140px;
        width: 320px;
        height: 320px;
        background: radial-gradient(circle, rgba(255, 138, 42, 0.45) 0%, rgba(255, 209, 102, 0.1) 55%, rgba(12, 16, 22, 0) 70%);
        filter: blur(6px);
    }

    .hero::after {
        content: "";
        position: absolute;
        bottom: -140px;
        left: -120px;
        width: 280px;
        height: 280px;
        background: radial-gradient(circle, rgba(79, 172, 254, 0.25) 0%, rgba(12, 16, 22, 0) 70%);
        filter: blur(8px);
    }

    .hero-title {
        font-size: 2.25rem;
        margin-bottom: 0.3rem;
    }

    .hero-subtitle {
        color: var(--muted);
        font-size: 1rem;
        margin-top: 0.2rem;
    }

    .chips {
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-top: 1rem;
    }

    .chip {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: 0.25rem 0.8rem;
        font-size: 0.85rem;
        color: var(--text);
    }

    .panel {
        background: linear-gradient(180deg, var(--panel) 0%, var(--panel-2) 100%);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(10px);
    }

    .panel:hover {
        border-color: rgba(255, 255, 255, 0.18);
        box-shadow: 0 16px 34px rgba(0, 0, 0, 0.35);
    }

    .step-rail {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 0.9rem;
        margin: 1.1rem 0 1.6rem 0;
    }

    .step-card {
        display: flex;
        gap: 0.9rem;
        align-items: center;
        padding: 0.9rem 1rem;
        border-radius: 16px;
        border: 1px solid var(--border);
        background: rgba(255, 255, 255, 0.04);
    }

    .step-index {
        background: linear-gradient(135deg, var(--accent-3), var(--accent-4));
        color: #0f1218;
        font-weight: 700;
        border-radius: 12px;
        padding: 0.45rem 0.7rem;
        font-size: 0.85rem;
    }

    .step-card h4 {
        margin: 0;
        font-size: 0.95rem;
    }

    .step-card p {
        margin: 0.2rem 0 0 0;
        color: var(--muted);
        font-size: 0.85rem;
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(120px, 1fr));
        gap: 0.8rem;
        margin: 1rem 0 1.4rem 0;
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 0.8rem 1rem;
    }

    .metric-card h4 {
        margin: 0;
        font-size: 0.8rem;
        color: var(--muted);
    }

    .metric-card p {
        margin: 0.2rem 0 0 0;
        font-size: 1.15rem;
        font-weight: 600;
        color: var(--text);
    }

    .thin-divider {
        height: 1px;
        background: var(--border);
        margin: 1.5rem 0;
    }

    .output-card img {
        border-radius: 14px;
        border: 1px solid var(--border);
        background: #0f141c;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.35);
    }

    .muted {
        color: var(--muted);
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="panel hero">
        <h1 class="hero-title">ResU-Net Surrogate for 2D Topology Optimization</h1>
        <p class="hero-subtitle">Design BCs, generate AI topology proposals instantly, and validate with FEA.</p>
        <div class="chips">
            <span class="chip">Physics-aware</span>
            <span class="chip">Real-time inference</span>
            <span class="chip">SIMP ground truth</span>
            <span class="chip">40x40 grid</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="step-rail">
        <div class="step-card">
            <div class="step-index">01</div>
            <div>
                <h4>Define BCs</h4>
                <p>Loads, supports, and rollers.</p>
            </div>
        </div>
        <div class="step-card">
            <div class="step-index">02</div>
            <div>
                <h4>Tune Quality</h4>
                <p>Auto cleanup and optional SIMP refinement.</p>
            </div>
        </div>
        <div class="step-card">
            <div class="step-index">03</div>
            <div>
                <h4>Run & Export</h4>
                <p>Preview and download the topology.</p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("Domain & Optimization Parameters")
nelx = st.sidebar.number_input("Grid X (nelx)", min_value=10, max_value=100, value=40)
nely = st.sidebar.number_input("Grid Y (nely)", min_value=10, max_value=100, value=40)
volfrac = st.sidebar.slider("Volume Fraction", min_value=0.1, max_value=1.0, value=0.4, step=0.05, key="volfrac")

st.sidebar.header("Model Settings")
checkpoint_path = st.sidebar.text_input("Model Checkpoint Path", value="resunet_40_last.pt")

if st.sidebar.button("Apply Best Preset", use_container_width=True):
    st.session_state["best_quality"] = True
    st.session_state["threshold"] = 0.5
    st.session_state["clean_mask"] = True
    st.session_state["min_size"] = 64
    st.session_state["min_hole"] = 64
    st.session_state["use_opening"] = True
    st.session_state["open_radius"] = 1
    st.session_state["use_closing"] = True
    st.session_state["close_radius"] = 2
    st.session_state["refine_steps"] = 20
    st.session_state["refine_rmin"] = 1.8
    st.session_state["fixed_preset"] = "Bottom Edge Dense"

if st.sidebar.button("Apply SIMP Match Preset", use_container_width=True):
    st.session_state["match_simp"] = True
    st.session_state["best_quality"] = False
    st.session_state["refine_steps"] = 25
    st.session_state["refine_rmin"] = 2.0
    st.session_state["fixed_preset"] = "Bottom Edge Dense"

best_quality = st.sidebar.checkbox("Best Quality (Auto)", value=True, key="best_quality")
match_simp = st.sidebar.checkbox("Match SIMP (Grayscale)", value=False, key="match_simp")
st.sidebar.caption("Outputs grayscale density instead of a binary mask.")
st.sidebar.caption("Overrides sliders with a stronger cleanup pipeline.")
threshold = st.sidebar.slider("Mask Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05, key="threshold")
clean_mask = st.sidebar.checkbox("Denoise Small Artifacts", value=True, key="clean_mask")
min_size = st.sidebar.number_input("Min Island Size", min_value=8, max_value=400, value=48, step=8, key="min_size")
min_hole = st.sidebar.number_input("Min Hole Size", min_value=8, max_value=400, value=48, step=8, key="min_hole")
use_opening = st.sidebar.checkbox("Smooth Spikes (Opening)", value=True, key="use_opening")
open_radius = st.sidebar.slider("Opening Radius", min_value=1, max_value=4, value=1, key="open_radius")
use_closing = st.sidebar.checkbox("Fill Gaps (Closing)", value=True, key="use_closing")
close_radius = st.sidebar.slider("Closing Radius", min_value=1, max_value=6, value=2, key="close_radius")

st.sidebar.header("Refinement (Optional)")
refine_steps = st.sidebar.slider("SIMP Refinement Steps", min_value=0, max_value=30, value=15, key="refine_steps")
refine_rmin = st.sidebar.slider("SIMP Filter Radius", min_value=1.0, max_value=3.0, value=1.8, step=0.1, key="refine_rmin")

st.sidebar.header("SIMP Ground Truth")
run_simp_only = st.sidebar.checkbox("Run SIMP Only (Highest Accuracy)", value=False, key="run_simp_only")
simp_iters = st.sidebar.slider("SIMP Iterations", min_value=10, max_value=150, value=80, step=5, key="simp_iters")
simp_rmin = st.sidebar.slider("SIMP rmin", min_value=1.0, max_value=3.5, value=2.0, step=0.1, key="simp_rmin")

st.sidebar.header("Shape Presets")
shape_preset = st.sidebar.selectbox("Preset", ["None", "T-shape", "L-shape"], key="shape_preset")
if st.sidebar.button("Apply Shape Preset", use_container_width=True):
    if shape_preset == "T-shape":
        preset_loads, preset_fixed = _t_shape_preset(nelx, nely)
    elif shape_preset == "L-shape":
        preset_loads, preset_fixed = _l_shape_preset(nelx, nely)
    else:
        preset_loads, preset_fixed = [], []

    if preset_loads:
        st.session_state["num_loads"] = len(preset_loads)
        for i, load in enumerate(preset_loads):
            st.session_state[f"lx_{i}"] = int(load["x"])
            st.session_state[f"ly_{i}"] = int(load["y"])
            st.session_state[f"fx_{i}"] = float(load.get("fx", 0.0))
            st.session_state[f"fy_{i}"] = float(load.get("fy", -1.0))

    if preset_fixed:
        st.session_state["fixed_preset"] = "Custom"
        st.session_state["num_fixed"] = len(preset_fixed)
        for i, fix in enumerate(preset_fixed):
            st.session_state[f"fix_x_{i}"] = int(fix["x"])
            st.session_state[f"fix_y_{i}"] = int(fix["y"])

if st.sidebar.button("Apply Perfect L-shape (SIMP)", use_container_width=True):
    preset_loads, preset_fixed = _l_shape_preset(nelx, nely)
    st.session_state["run_simp_only"] = True
    st.session_state["simp_iters"] = 100
    st.session_state["simp_rmin"] = 2.0
    st.session_state["volfrac"] = 0.5
    st.session_state["shape_preset"] = "L-shape"
    if preset_loads:
        st.session_state["num_loads"] = len(preset_loads)
        for i, load in enumerate(preset_loads):
            st.session_state[f"lx_{i}"] = int(load["x"])
            st.session_state[f"ly_{i}"] = int(load["y"])
            st.session_state[f"fx_{i}"] = float(load.get("fx", 0.0))
            st.session_state[f"fy_{i}"] = float(load.get("fy", -1.0))
    if preset_fixed:
        st.session_state["fixed_preset"] = "Custom"
        st.session_state["num_fixed"] = len(preset_fixed)
        for i, fix in enumerate(preset_fixed):
            st.session_state[f"fix_x_{i}"] = int(fix["x"])
            st.session_state[f"fix_y_{i}"] = int(fix["y"])

left_col, right_col = st.columns([1.2, 1], gap="large")

with left_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("1. Add Loads")
    st.write("Specify point loads on the grid.")
    num_loads = st.number_input("Number of Loads", min_value=1, max_value=10, value=1, key="num_loads")
    loads = []
    for i in range(num_loads):
        st.write(f"**Load {i+1}**")
        lx, ly = st.columns(2)
        l_x = lx.number_input(f"X coord (Load {i+1})", min_value=0, max_value=nelx, value=int(nelx/2), key=f"lx_{i}")
        l_y = ly.number_input(f"Y coord (Load {i+1})", min_value=0, max_value=nely, value=nely-1, key=f"ly_{i}")
        
        fx, fy = st.columns(2)
        f_x = fx.number_input(f"Force X (Load {i+1})", value=0.0, key=f"fx_{i}")
        f_y = fy.number_input(f"Force Y (Load {i+1})", value=-1.0, key=f"fy_{i}")
        loads.append({"x": l_x, "y": l_y, "fx": f_x, "fy": f_y})
    st.markdown("</div>", unsafe_allow_html=True)

with left_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("2. Add Fixed Supports")
    st.write("Specify nodes that are completely fixed (e.g., a wall).")
    
    fixed_preset = st.selectbox(
        "Quick Presets",
        ["Custom", "Bottom Edge Fixed", "Left Edge Fixed", "Bottom Edge Dense", "Left Edge Dense"],
        key="fixed_preset",
    )
    fixed = []
    
    if fixed_preset == "Bottom Edge Fixed":
        for i in range(0, nelx+1, max(1, int(nelx/10))):
            fixed.append({"x": i, "y": 0})
        st.write(f"Generated {len(fixed)} fixed nodes along the bottom.")
    elif fixed_preset == "Left Edge Fixed":
        for i in range(0, nely+1, max(1, int(nely/10))):
            fixed.append({"x": 0, "y": i})
        st.write(f"Generated {len(fixed)} fixed nodes along the left edge.")
    elif fixed_preset == "Bottom Edge Dense":
        for i in range(0, nelx + 1):
            fixed.append({"x": i, "y": 0})
        st.write(f"Generated {len(fixed)} fixed nodes along the bottom.")
    elif fixed_preset == "Left Edge Dense":
        for i in range(0, nely + 1):
            fixed.append({"x": 0, "y": i})
        st.write(f"Generated {len(fixed)} fixed nodes along the left edge.")
    else:
        num_fixed = st.number_input("Number of Fixed Nodes", min_value=1, max_value=50, value=2, key="num_fixed")
        for i in range(num_fixed):
            fx_col, fy_col = st.columns(2)
            fixed_x = fx_col.number_input(f"X coord (Fixed {i+1})", min_value=0, max_value=nelx, value=0, key=f"fix_x_{i}")
            fixed_y = fy_col.number_input(f"Y coord (Fixed {i+1})", min_value=0, max_value=nely, value=0, key=f"fix_y_{i}")
            fixed.append({"x": fixed_x, "y": fixed_y})
    st.markdown("</div>", unsafe_allow_html=True)

with left_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("3. Add Roller Supports (Optional)")
    st.write("Rollers constrain a single axis (x or y) at a node.")
    enable_rollers = st.checkbox("Enable Roller Supports", value=False)
    rollers = []

    if enable_rollers:
        num_rollers = st.number_input("Number of Rollers", min_value=1, max_value=20, value=1)
        for i in range(num_rollers):
            st.write(f"**Roller {i+1}**")
            rx_col, ry_col = st.columns(2)
            r_x = rx_col.number_input(
                f"X coord (Roller {i+1})",
                min_value=0,
                max_value=nelx,
                value=0,
                key=f"roller_x_{i}",
            )
            r_y = ry_col.number_input(
                f"Y coord (Roller {i+1})",
                min_value=0,
                max_value=nely,
                value=0,
                key=f"roller_y_{i}",
            )
            axis = st.selectbox(
                f"Axis constrained (Roller {i+1})",
                options=["x", "y"],
                index=1,
                key=f"roller_axis_{i}",
            )
            rollers.append({"x": r_x, "y": r_y, "axis": axis})
    st.markdown("</div>", unsafe_allow_html=True)

supports_count = len(fixed) + len(rollers)

bc_data = {
    "nelx": nelx,
    "nely": nely,
    "volfrac": volfrac,
    "loads": loads,
    "fixed": fixed,
    "rollers": rollers,
}

with right_col:
    st.markdown("<div class='panel output-card'>", unsafe_allow_html=True)
    st.subheader("3. Run & Preview")
    st.write("Generate a topology proposal from the current BCs.")
    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <h4>Grid</h4>
                <p>{nelx} x {nely}</p>
            </div>
            <div class="metric-card">
                <h4>Volume Fraction</h4>
                <p>{volfrac:.2f}</p>
            </div>
            <div class="metric-card">
                <h4>Loads</h4>
                <p>{len(loads)}</p>
            </div>
            <div class="metric-card">
                <h4>Supports</h4>
                <p>{supports_count}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    status_holder = st.empty()
    run = st.button("Run Optimization", use_container_width=True)

    os.makedirs("outputs", exist_ok=True)
    temp_json_path = "outputs/temp_bc.json"
    out_img_path = "outputs/pred.png"

    if run:
        with open(temp_json_path, "w") as f:
            json.dump(bc_data, f, indent=4)

        status_holder.info("Input boundary conditions generated. Running inference...")
        fixed_points = [(int(p["x"]), int(p["y"])) for p in fixed]

        if run_simp_only:
            try:
                from src.data.simp_solver import run_simp

                density, _ = run_simp(
                    nelx=nelx,
                    nely=nely,
                    loads=loads,
                    fixed=fixed_points,
                    rollers=rollers,
                    volfrac=volfrac,
                    rmin=float(simp_rmin),
                    n_iter=int(simp_iters),
                    verbose=False,
                )
                img = (np.clip(density, 0.0, 1.0) * 255).astype(np.uint8)
                Image.fromarray(img, mode="L").save(out_img_path)
                status_holder.success("SIMP Complete!")
            except Exception as exc:
                status_holder.error(f"SIMP failed: {str(exc)}")
        else:
            if not os.path.exists(checkpoint_path):
                status_holder.error(
                    f"Cannot find model checkpoint at `{checkpoint_path}`. Please ensure the model file is accessible or train the model first."
                )
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "src.inference.infer",
                    "--weights",
                    checkpoint_path,
                    "--bc-json",
                    temp_json_path,
                    "--out",
                    out_img_path,
                ]
                if best_quality:
                    cmd.extend(
                        [
                            "--threshold-auto",
                            "--prob-blur",
                            "0.7",
                            "--clean",
                            "--min-size",
                            "64",
                            "--min-hole",
                            "64",
                            "--open",
                            "--open-radius",
                            "1",
                            "--close",
                            "--close-radius",
                            "2",
                            "--keep-largest",
                        ]
                    )
                else:
                    cmd.extend(["--threshold", str(threshold)])
                    if clean_mask:
                        cmd.extend(["--clean", "--min-size", str(int(min_size)), "--min-hole", str(int(min_hole))])
                    if use_opening:
                        cmd.extend(["--open", "--open-radius", str(int(open_radius))])
                    if use_closing:
                        cmd.extend(["--close", "--close-radius", str(int(close_radius))])
                if match_simp:
                    cmd.append("--output-density")
                if refine_steps > 0:
                    cmd.extend(
                        [
                            "--refine-steps",
                            str(int(refine_steps)),
                            "--refine-rmin",
                            str(float(refine_rmin)),
                        ]
                    )

                try:
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    if result.returncode == 0:
                        status_holder.success("Optimization Complete!")
                    else:
                        status_holder.error("Inference script failed.")
                        st.code(result.stderr)
                except Exception as e:
                    status_holder.error(f"Execution Error: {str(e)}")

    if os.path.exists(out_img_path):
        image = Image.open(out_img_path)
        st.image(image, caption="Optimized Topology Setup", width=720)

        with open(out_img_path, "rb") as handle:
            st.download_button(
                "Download PNG",
                data=handle,
                file_name="topology.png",
                mime="image/png",
                use_container_width=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("BC JSON Preview")
    st.code(json.dumps(bc_data, indent=2), language="json")
    st.markdown("</div>", unsafe_allow_html=True)
