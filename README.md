# Connecting Rod Digital Twin (ROM)

A **Reduced Order Model (ROM)** and interactive **digital twin** for a connecting rod, built from FEA/CAE simulation snapshots. The project uses **Proper Orthogonal Decomposition (POD)** via SVD and **Radial Basis Function (RBF)** interpolation to predict geometry and von Mises stress fields in real time from seven geometric design parameters.

Developed for the *Digital Twins* course (Tor Vergata Roma).

---

## Overview

High-fidelity finite-element simulations are expensive to run for every design variant. This project compresses 80 pre-computed snapshots into a low-dimensional surrogate model that:

- Reconstructs **3D geometry** and **stress fields** from parameter inputs in milliseconds
- Provides an interactive **PyVista dashboard** with live sliders
- Estimates **fatigue life** from peak von Mises stress
- Supports **design optimization** over Latin Hypercube Sampling (LHS) virtual candidates
- Exports results to **ParaView** (`.vtp`) for high-quality rendering

### ROM Pipeline

```
Design Parameters (7D)
        │
        ▼
  RBF Interpolator  ──►  POD coefficients (α)
        │                        │
        │                        ▼
        │              SVD basis (U) + mean field
        │                        │
        ▼                        ▼
  Geometry (10 modes)    Stress (24 modes)
        │                        │
        └────────┬───────────────┘
                 ▼
        Real-time 3D Digital Twin
```

| Component | POD modes | Purpose |
|-----------|-----------|---------|
| Geometry  | 10        | Smooth shape variation |
| Stress    | 24        | Capture sharp stress concentrations (~99.99% energy) |

Training uses the first **70 snapshots**; the last **10** (shapes 71–80) are held out for unseen-data validation.

---

## Design Parameters

Each snapshot is defined by seven normalized geometric parameters (scaling factors from CAD/FEA):

| # | Parameter | Description |
|---|-----------|-------------|
| 1 | Internal Edge Size | Internal edge scaling |
| 2 | Upper Outer Edge | Upper outer edge scaling |
| 3 | Curve Offset | External curve offset |
| 4 | Rod Width | Rod width scaling |
| 5 | Rod Thickness | Rod thickness scaling |
| 6 | Big Eye Diameter | Large eye diameter scaling |
| 7 | Small Eye Diameter | Small eye diameter scaling |

Parameter values are stored in `Stress/doe.csv` (semicolon-separated).

---

## Project Structure

```
PythonProject/
├── digital_twin_app.py      # Main interactive digital twin dashboard
├── lhs_generator.py         # Generate 1000 LHS virtual design samples
├── read_doe.py              # Utility: inspect DoE CSV
│
├── stress_validation.py     # 70/10 hold-out validation (bar chart)
├── kfold_validation.py      # 5-fold CV with metrics and error plots
├── unseen_error_plot.py     # Per-snapshot error for unseen shapes 71–80
├── compare_modes_scatter.py # Compare 12 vs 24 POD modes (scatter)
├── generate_cv_plots.py       # Relative error per fold + error per snapshot
│
├── pod_energy.py            # POD cumulative energy retention plot
├── shape_pca_analysis.py    # PCA on geometric parameters
├── plot_spatial_modes.py    # Visualize first 24 spatial POD modes
├── distance_map.py          # Geometry reconstruction error map
├── pareto_plot.py           # Accuracy vs complexity (Pareto frontier)
├── visualize.py             # Basic geometry + deformation visualization
│
├── doe.csv                  # Geometry DoE (80 snapshots)
├── doe_virtual_1000.csv     # Generated LHS virtual samples
├── points.bin               # Base mesh node coordinates
├── Snapshots/               # Geometry snapshot binaries (snapshot_N.bin)
├── Stress/
│   ├── doe.csv              # Stress DoE (80 snapshots)
│   ├── Snapshots/           # Stress snapshot binaries (6-component tensor)
│   ├── settings.json        # FEA export settings
│   └── outputDefinition.json
└── README.md
```

> **Note:** Binary snapshot folders (`Snapshots/`, `Stress/Snapshots/`) and `points.bin` are required at runtime but may not be included in the repository due to file size. Place them in the project root before running scripts.

---

## Requirements

- Python 3.8+
- [NumPy](https://numpy.org/)
- [Pandas](https://pandas.pydata.org/)
- [SciPy](https://scipy.org/)
- [Matplotlib](https://matplotlib.org/)
- [scikit-learn](https://scikit-learn.org/)
- [PyVista](https://docs.pyvista.org/) (3D visualization)

Install dependencies:

```bash
pip install numpy pandas scipy matplotlib scikit-learn pyvista
```

---

## Quick Start

### 1. Interactive Digital Twin (main application)

```bash
python digital_twin_app.py
```

This launches a PyVista window with:

- **7 sliders** — adjust geometric parameters in real time
- **Stress colormap** — von Mises stress field on the 3D mesh
- **Peak stress & fatigue life** — live readout in the corner
- **Auto-Optimize** — searches 1000 LHS samples for the lightest design under 500 MPa peak stress
- **Export to ParaView** — saves `Connecting_Rod_Export.vtp`

### 2. Generate virtual design samples

```bash
python lhs_generator.py
```

Creates `doe_virtual_1000.csv` and shows a 3D LHS distribution plot.

### 3. Inspect DoE data

```bash
python read_doe.py
```

---

## Validation & Analysis Scripts

| Script | What it does | Output |
|--------|--------------|--------|
| `stress_validation.py` | 70/10 split; compares peak stress (CFD vs ROM) | Interactive bar chart |
| `kfold_validation.py` | 5-fold CV with R², RMSE, MAE; error histogram & box plot | `Error_Histogram.png`, `Error_Boxplot.png` |
| `unseen_error_plot.py` | Absolute error per unseen snapshot (71–80) | `Unseen_Data_Error_BarChart.png` |
| `compare_modes_scatter.py` | 12 vs 24 modes on 5-fold CV | `Scatter_12_vs_24_Modes.png` |
| `generate_cv_plots.py` | Relative error per fold; absolute error across all 80 snapshots | `Relative_Error_per_Fold.png`, `Absolute_Error_per_Snapshot_80.png` |
| `pod_energy.py` | Cumulative POD energy vs number of modes | `POD_Energy_Retention.png` |
| `shape_pca_analysis.py` | PCA variance on geometric parameters | `Shape_PCA_Variance.png` |
| `plot_spatial_modes.py` | Renders spatial POD modes 1–24 | `POD_Modes_1_to_12.png`, `POD_Modes_13_to_24.png` |
| `distance_map.py` | Point-to-point geometry reconstruction error | Interactive 3D heatmap |
| `pareto_plot.py` | RMSE vs number of modes (accuracy–complexity trade-off) | `Pareto_Frontier.png` |
| `visualize.py` | First geometry snapshot with deformation magnitude | `connecting_rod_snapshot.vtk` |

---

## Data Format

### DoE CSV

Semicolon-separated (`;`). First column is snapshot ID; remaining columns are the seven parameters.

```
S;RBF Source-edges-internal Scaling y;...
snapshot_1.bin;1;1;0;1;1;1;1
snapshot_2.bin;0.704;1.038;-0.305;...
```

### Binary snapshots

Files use a **counted float64** format:

1. First 8 bytes: little-endian `uint64` — number of values
2. Remaining bytes: `float64` array of that length

- **Geometry snapshots** (`Snapshots/snapshot_N.bin`): flattened `(x, y, z)` coordinates per node
- **Stress snapshots** (`Stress/Snapshots/snapshot_N.bin`): 6-component stress tensor per node (converted to von Mises scalar in code)

---

## Methodology

### POD / SVD

For a snapshot matrix **S** (columns = simulations, rows = field DOFs):

1. Subtract the mean: `S₀ = S − mean(S)`
2. SVD: `S₀ = U Σ Vᵀ`
3. Retain top `r` modes: `Ŝ = mean + U_r (U_rᵀ S₀)`

### Surrogate model

RBF interpolation maps design parameters **X** → POD coefficients **α**:

```
α(X_new) = RBF(X_train, α_train)(X_new)
Ŝ(X_new) = mean + U_r · α(X_new)ᵀ
```

The digital twin uses a **linear** RBF kernel; validation scripts use **thin-plate spline** for higher accuracy.

### Fatigue estimation

A simplified S–N curve model from peak von Mises stress:

- ≤ 200 MPa → infinite life (safe)
- ≥ 600 MPa → immediate failure
- Between → estimated cycle count from a log-linear interpolation

---

## Key Results

- **24 stress POD modes** retain ~99.99% of field energy (see `pod_energy.py`)
- **10 geometry modes** capture smooth shape variation
- **5-fold cross-validation** reports R², RMSE, and MAE on peak von Mises stress
- **12 vs 24 modes**: 24 modes improve peak-stress prediction at the cost of higher complexity (see `compare_modes_scatter.py`, `pareto_plot.py`)

---

## License

Academic project — Tor Vergata Roma, Digital Twins course.
