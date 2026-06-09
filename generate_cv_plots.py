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
    return np.sqrt(0.5 * ((s_xx - s_yy)**2 + (s_yy - s_zz)**2 + (s_zz - s_xx)**2 + 6 * (s_xy**2 + s_yz**2 + s_xz**2)))

# --- 1. بارگذاری داده‌ها ---
print("1. Loading Data...")
df = pd.read_csv("Stress/doe.csv", sep=';')
X_params = df.iloc[:, 1:].values
snaps_dir = "Stress/Snapshots"
files = sorted([f for f in os.listdir(snaps_dir) if f.endswith(".bin") and "points" not in f],
               key=lambda x: int(x.split('_')[1].split('.')[0]))

stress_list = [compute_von_mises(read_counted_f64(os.path.join(snaps_dir, f))) for f in files]
S = np.column_stack(stress_list)

# --- 2. تنظیمات K-Fold و آرایه‌های ذخیره خطا ---
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_errors_12, fold_errors_24 = [], []
abs_errors_12, abs_errors_24 = np.zeros(80), np.zeros(80)

for fold, (train_idx, test_idx) in enumerate(kf.split(X_params)):
    X_train, X_test = X_params[train_idx], X_params[test_idx]
    S_train, S_test = S[:, train_idx], S[:, test_idx]

    mean_s = np.mean(S_train, axis=1, keepdims=True)
    S0_train = S_train - mean_s
    U, _, _ = np.linalg.svd(S0_train, full_matrices=False)

    # حالت 12 مود
    Ur_12 = U[:, :12]
    interp_12 = RBFInterpolator(X_train, np.dot(Ur_12.T, S0_train).T, kernel='thin_plate_spline')
    S_pred_12 = mean_s.flatten()[:, None] + np.dot(Ur_12, interp_12(X_test).T)
    fold_errors_12.append(np.linalg.norm(S_test - S_pred_12) / np.linalg.norm(S_test))
    abs_errors_12[test_idx] = np.abs(np.max(S_test, axis=0) - np.max(S_pred_12, axis=0))

    # حالت 24 مود
    Ur_24 = U[:, :24]
    interp_24 = RBFInterpolator(X_train, np.dot(Ur_24.T, S0_train).T, kernel='thin_plate_spline')
    S_pred_24 = mean_s.flatten()[:, None] + np.dot(Ur_24, interp_24(X_test).T)
    fold_errors_24.append(np.linalg.norm(S_test - S_pred_24) / np.linalg.norm(S_test))
    abs_errors_24[test_idx] = np.abs(np.max(S_test, axis=0) - np.max(S_pred_24, axis=0))

# --- 3. رسم نمودار اول: Relative Error per Fold ---
plt.figure(figsize=(9, 5))
folds = np.arange(1, 6)
plt.plot(folds, fold_errors_12, marker='o', linestyle='-', color='#1f77b4', lw=2, label='12 Stress Modes')
plt.plot(folds, fold_errors_24, marker='s', linestyle='-', color='#ff7f0e', lw=2, label='24 Stress Modes')
plt.xlabel('Fold Number', fontsize=12)
plt.ylabel('Relative Error', fontsize=12)
plt.title('5-Fold Cross Validation: Relative Error per Fold', fontsize=13, fontweight='bold')
plt.xticks(folds)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('Relative_Error_per_Fold.png', dpi=300)
plt.close()

# --- 4. رسم نمودار دوم: Absolute Error per Snapshot ---
plt.figure(figsize=(12, 5))
snapshot_ids = np.arange(1, 81)
plt.plot(snapshot_ids, abs_errors_12, marker='.', linestyle='-', color='blue', alpha=0.6, label='12 Stress Modes')
plt.plot(snapshot_ids, abs_errors_24, marker='.', linestyle='-', color='red', alpha=0.7, label='24 Stress Modes')
plt.xlabel('Snapshot ID', fontsize=12)
plt.ylabel('Absolute Peak Stress Error (MPa)', fontsize=12)
plt.title('Absolute Peak Stress Error per Snapshot (1 to 80)', fontsize=13, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('Absolute_Error_per_Snapshot_80.png', dpi=300)
plt.close()

print("Both plots generated successfully!")