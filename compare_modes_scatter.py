import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
from sklearn.model_selection import KFold
import os
import struct


# --- توابع کمکی ---
def read_counted_f64(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        n_values = struct.unpack("<Q", raw)[0]
        return np.fromfile(f, dtype="<f8", count=n_values)


def compute_von_mises(stress_array):
    s = stress_array.reshape(-1, 6)
    s_xx, s_yy, s_zz = s[:, 0], s[:, 1], s[:, 2]
    s_xy, s_yz, s_xz = s[:, 3], s[:, 4], s[:, 5]
    return np.sqrt(
        0.5 * ((s_xx - s_yy) ** 2 + (s_yy - s_zz) ** 2 + (s_zz - s_xx) ** 2 + 6 * (s_xy ** 2 + s_yz ** 2 + s_xz ** 2)))


# --- 1. بارگذاری داده‌ها ---
print("1. Loading Data...")
df = pd.read_csv("Stress/doe.csv", sep=';')
X_params = df.iloc[:, 1:].values
snaps_dir = "Stress/Snapshots"
files = sorted([f for f in os.listdir(snaps_dir) if f.endswith(".bin") and "points" not in f],
               key=lambda x: int(x.split('_')[1].split('.')[0]))

stress_list = [compute_von_mises(read_counted_f64(os.path.join(snaps_dir, f))) for f in files]
S = np.column_stack(stress_list)

# --- 2. اجرای K-Fold برای 12 و 24 مود ---
print("2. Running 5-Fold CV for 12 and 24 Modes...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

peak_true_all = []
peak_pred_12_all = []
peak_pred_24_all = []

for fold, (train_idx, test_idx) in enumerate(kf.split(X_params)):
    X_train, X_test = X_params[train_idx], X_params[test_idx]
    S_train, S_test = S[:, train_idx], S[:, test_idx]

    mean_s = np.mean(S_train, axis=1, keepdims=True)
    S0_train = S_train - mean_s
    U, _, _ = np.linalg.svd(S0_train, full_matrices=False)

    # تست با 12 مود
    Ur_12 = U[:, :12]
    alpha_train_12 = np.dot(Ur_12.T, S0_train).T
    interp_12 = RBFInterpolator(X_train, alpha_train_12, kernel='thin_plate_spline')
    alpha_pred_12 = interp_12(X_test)
    S_pred_12 = mean_s.flatten()[:, None] + np.dot(Ur_12, alpha_pred_12.T)

    # تست با 24 مود
    Ur_24 = U[:, :24]
    alpha_train_24 = np.dot(Ur_24.T, S0_train).T
    interp_24 = RBFInterpolator(X_train, alpha_train_24, kernel='thin_plate_spline')
    alpha_pred_24 = interp_24(X_test)
    S_pred_24 = mean_s.flatten()[:, None] + np.dot(Ur_24, alpha_pred_24.T)

    peak_true_all.extend(np.max(S_test, axis=0))
    peak_pred_12_all.extend(np.max(S_pred_12, axis=0))
    peak_pred_24_all.extend(np.max(S_pred_24, axis=0))

# --- 3. رسم نمودار مقایسه‌ای ---
print("3. Generating Overlapping Scatter Plot...")
plt.figure(figsize=(10, 8))

# رسم 12 مود (دایره‌های توخالی آبی)
plt.scatter(peak_true_all, peak_pred_12_all, facecolors='none', edgecolors='blue', s=60, linewidths=1.5,
            label='12 POD Modes')

# رسم 24 مود (ضربدرهای قرمز)
plt.scatter(peak_true_all, peak_pred_24_all, marker='x', color='red', s=60, linewidths=1.5, label='24 POD Modes')

# خط ایده آل 1:1
min_val = min(min(peak_true_all), min(peak_pred_12_all), min(peak_pred_24_all))
max_val = max(max(peak_true_all), max(peak_pred_12_all), max(peak_pred_24_all))
plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Perfect Prediction (1:1)')

plt.xlabel('True Peak von Mises Stress (CFD) [MPa]', fontsize=12)
plt.ylabel('Predicted Peak Stress (ROM) [MPa]', fontsize=12)
plt.title('5-Fold Cross Validation: 12 vs 24 POD Modes', fontsize=14, fontweight='bold')
plt.legend(loc='upper left', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

# ذخیره عکس
plt.savefig('Scatter_12_vs_24_Modes.png', dpi=300)
print("   -> Saved 'Scatter_12_vs_24_Modes.png'")
plt.show()