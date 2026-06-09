import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
import os
import struct

# --- توابع کمکی برای خواندن داده‌ها ---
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

# --- 1. بارگذاری داده‌ها ---
print("1. Loading Data for 70/10 Unseen Split Analysis...")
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

# --- 2. تقسیم داده‌ها (70 تا برای آموزش، 10 تا برای تست) ---
print("2. Splitting Data (Train: 1-70, Test: 71-80)...")
X_train, X_test = X_params[:70], X_params[70:]
S_train, S_test = S[:, :70], S[:, 70:]

# --- 3. آموزش مدل با 24 مود ---
print("3. Training 24-Mode ROM on 70 Snapshots...")
mean_s = np.mean(S_train, axis=1, keepdims=True)
S0_train = S_train - mean_s
U, _, _ = np.linalg.svd(S0_train, full_matrices=False)
Ur = U[:, :24]
alpha_train = np.dot(Ur.T, S0_train).T

interp = RBFInterpolator(X_train, alpha_train, kernel='thin_plate_spline')

# --- 4. پیش‌بینی روی 10 داده نادیده ---
print("4. Predicting Peak Stress on Unseen Data...")
alpha_pred = interp(X_test)
S_pred = mean_s.flatten()[:, None] + np.dot(Ur, alpha_pred.T)

peak_true = np.max(S_test, axis=0)
peak_pred = np.max(S_pred, axis=0)
absolute_errors = np.abs(peak_true - peak_pred)

# --- 5. رسم نمودار ---
print("5. Generating Error Bar Chart...")
test_snapshot_ids = np.arange(71, 81)

plt.figure(figsize=(10, 6))
bars = plt.bar(test_snapshot_ids, absolute_errors, color='#E6842A', edgecolor='black', alpha=0.85)

# اضافه کردن مقدار خطا بالای هر ستون
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f'{yval:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.title('Absolute Peak Stress Error per Unseen Snapshot (Shapes 71-80)', fontsize=14, fontweight='bold')
plt.xlabel('Test Snapshot ID (Unseen Data)', fontsize=12)
plt.ylabel('Absolute Error (MPa)', fontsize=12)
plt.xticks(test_snapshot_ids)
plt.grid(axis='y', linestyle='--', alpha=0.6)

# خط میانگین
mean_err = np.mean(absolute_errors)
plt.axhline(mean_err, color='red', linestyle='dashed', linewidth=2, label=f'Mean Error ({mean_err:.1f} MPa)')
plt.legend()
plt.tight_layout()

plt.savefig('Unseen_Data_Error_BarChart.png', dpi=300)
print("   -> Saved 'Unseen_Data_Error_BarChart.png'")
plt.show()