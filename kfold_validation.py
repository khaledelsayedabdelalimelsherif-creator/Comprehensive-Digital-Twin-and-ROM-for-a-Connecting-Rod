import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import struct

def read_counted_f64(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        n_values = struct.unpack("<Q", raw)[0]
        return np.fromfile(f, dtype="<f8", count=n_values)

def compute_von_mises(stress_array):
    s = stress_array.reshape(-1, 6)
    s_xx, s_yy, s_zz = s[:, 0], s[:, 1], s[:, 2]
    s_xy, s_yz, s_xz = s[:, 3], s[:, 4], s[:, 5]
    von_mises = np.sqrt(
        0.5 * ((s_xx - s_yy) ** 2 + (s_yy - s_zz) ** 2 + (s_zz - s_xx) ** 2 + 6 * (s_xy ** 2 + s_yz ** 2 + s_xz ** 2)))
    return von_mises

print("1. Loading Stress Data for K-Fold and Computing von Mises...")
df = pd.read_csv("Stress/doe.csv", sep=';')
X_params = df.iloc[:, 1:].values
snaps_dir = "Stress/Snapshots"
files = sorted([f for f in os.listdir(snaps_dir) if f.endswith(".bin") and "points" not in f],
               key=lambda x: int(x.split('_')[1].split('.')[0]))

stress_list = []
for f in files:
    raw_stress = read_counted_f64(os.path.join(snaps_dir, f))
    vm_stress = compute_von_mises(raw_stress)
    stress_list.append(vm_stress)

S = np.column_stack(stress_list)

print("2. Initializing 5-Fold Cross Validation...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

peak_true_all = []
peak_pred_all = []

for fold, (train_idx, test_idx) in enumerate(kf.split(X_params)):
    print(f"   -> Processing Fold {fold + 1}...")

    X_train, X_test = X_params[train_idx], X_params[test_idx]
    S_train, S_test = S[:, train_idx], S[:, test_idx]

    # POD Application
    mean_s = np.mean(S_train, axis=1, keepdims=True)
    S0_train = S_train - mean_s
    U, _, _ = np.linalg.svd(S0_train, full_matrices=False)

    # 24 Modes for high-fidelity stress capture
    Ur = U[:, :24]
    alpha_train = np.dot(Ur.T, S0_train).T

    # RBF Training and Inference (Using thin_plate_spline for better accuracy)
    interp = RBFInterpolator(X_train, alpha_train, kernel='thin_plate_spline')
    alpha_pred = interp(X_test)
    S_pred = mean_s.flatten()[:, None] + np.dot(Ur, alpha_pred.T)

    # Extract peak von Mises stress
    peak_true = np.max(S_test, axis=0)
    peak_pred_fold = np.max(S_pred, axis=0)

    peak_true_all.extend(peak_true)
    peak_pred_all.extend(peak_pred_fold)

print("\n3. Calculating Validation Metrics...")
rmse = np.sqrt(mean_squared_error(peak_true_all, peak_pred_all))
mae = mean_absolute_error(peak_true_all, peak_pred_all)
r2 = r2_score(peak_true_all, peak_pred_all)

print(f"   -> R-squared (R2): {r2:.4f}")
print(f"   -> Root Mean Square Error (RMSE): {rmse:.2f} MPa")
print(f"   -> Mean Absolute Error (MAE): {mae:.2f} MPa\n")

print("4. Rendering Validation Scatter Plot...")
plt.figure(figsize=(8, 8))
plt.scatter(peak_true_all, peak_pred_all, color='#4C72B0', edgecolor='white', s=80, alpha=0.8,
            label='Validation Points')

min_val = min(min(peak_true_all), min(peak_pred_all))
max_val = max(max(peak_true_all), max(peak_pred_all))
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction (1:1)')

plt.xlabel('True Peak von Mises Stress (CFD)', fontsize=12)
plt.ylabel('Predicted Peak von Mises Stress (ROM)', fontsize=12)
plt.title('Advanced K-Fold Validation (5 Folds - 24 Modes)', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
# ==============================================================================
# NEW MODULE: ERROR DISTRIBUTION ANALYSIS (Histogram & Box Plot)
# ==============================================================================
print("5. Generating Error Distribution Plots...")

# محاسبه خطای مطلق برای تمام 80 نقطه
absolute_errors = np.abs(np.array(peak_true_all) - np.array(peak_pred_all))

# --- Plot 1: Histogram ---
plt.figure(figsize=(10, 6))
plt.hist(absolute_errors, bins=15, color='#4C72B0', edgecolor='black', alpha=0.7)
plt.axvline(np.mean(absolute_errors), color='red', linestyle='dashed', linewidth=2,
            label=f'Mean Error: {np.mean(absolute_errors):.2f} MPa')

plt.title('Histogram of Absolute Peak Stress Errors (24 Modes)', fontsize=14, fontweight='bold')
plt.xlabel('Absolute Peak Stress Error (MPa)', fontsize=12)
plt.ylabel('Frequency (Number of Snapshots)', fontsize=12)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('Error_Histogram.png', dpi=300)
print("   -> Saved 'Error_Histogram.png'")

# --- Plot 2: Box Plot ---
plt.figure(figsize=(8, 6))
plt.boxplot(absolute_errors, vert=True, patch_artist=True,
            boxprops=dict(facecolor='#55A868', color='black', alpha=0.7),
            medianprops=dict(color='red', linewidth=2),
            whiskerprops=dict(color='black', linewidth=1.5),
            capprops=dict(color='black', linewidth=1.5))

plt.title('Box Plot of Peak Stress Errors (24 Modes)', fontsize=14, fontweight='bold')
plt.ylabel('Absolute Error (MPa)', fontsize=12)
plt.xticks([1], ['24 POD Modes (5-Fold CV)'], fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('Error_Boxplot.png', dpi=300)
print("   -> Saved 'Error_Boxplot.png'")

plt.show()