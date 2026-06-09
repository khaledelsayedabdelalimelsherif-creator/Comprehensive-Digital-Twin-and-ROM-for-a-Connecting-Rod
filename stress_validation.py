import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
import os
import struct


# Standard function to read binary snapshot files
def read_counted_f64(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        n_values = struct.unpack("<Q", raw)[0]
        return np.fromfile(f, dtype="<f8", count=n_values)


# Function to calculate equivalent von Mises stress
def compute_von_mises(stress_array):
    """
    Converts 6-component stress tensors into a single scalar von Mises stress.
    """
    s = stress_array.reshape(-1, 6)
    s_xx, s_yy, s_zz = s[:, 0], s[:, 1], s[:, 2]
    s_xy, s_yz, s_xz = s[:, 3], s[:, 4], s[:, 5]

    von_mises = np.sqrt(
        0.5 * ((s_xx - s_yy) ** 2 + (s_yy - s_zz) ** 2 + (s_zz - s_xx) ** 2 + 6 * (s_xy ** 2 + s_yz ** 2 + s_xz ** 2)))
    return von_mises


print("1. Loading Stress Data and Computing von Mises...")
df = pd.read_csv("Stress/doe.csv", sep=';')
X_params = df.iloc[:, 1:].values
snaps_dir = "Stress/Snapshots"
files = sorted([f for f in os.listdir(snaps_dir) if f.endswith(".bin") and "points" not in f],
               key=lambda x: int(x.split('_')[1].split('.')[0]))

# Load all 80 stress snapshots and convert to von Mises scalar
stress_list = []
for f in files:
    raw_stress = read_counted_f64(os.path.join(snaps_dir, f))
    vm_stress = compute_von_mises(raw_stress)
    stress_list.append(vm_stress)

S = np.column_stack(stress_list)

# Apply 70/10 Split as requested by the Professor
n_train = 70
n_test = S.shape[1] - n_train
print(f"Data Split: {n_train} Training, {n_test} Validation.")

X_train, X_test = X_params[:n_train], X_params[n_train:]
S_train, S_test = S[:, :n_train], S[:, n_train:]

print("2. Computing SVD / POD for Stress Data...")
mean_s = np.mean(S_train, axis=1, keepdims=True)
S0_train = S_train - mean_s
U, _, _ = np.linalg.svd(S0_train, full_matrices=False)

# Select 24 Modes for stress to capture sharp concentrations
r = 24
Ur = U[:, :r]
alpha_train = np.dot(Ur.T, S0_train).T

print("3. Training RBF Neural Network...")
interp = RBFInterpolator(X_train, alpha_train, kernel='linear')

print("4. Predicting unseen validation shapes...")
alpha_pred = interp(X_test)
S_pred = mean_s.flatten()[:, None] + np.dot(Ur, alpha_pred.T)

# Extract peak von Mises stress (maximum scalar value)
peak_true = np.max(S_test, axis=0)
peak_pred = np.max(S_pred, axis=0)

print("5. Plotting Validation Results...")
x = np.arange(len(peak_true))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width / 2, peak_true, width, label='CFD Original', color='#4C72B0')
rects2 = ax.bar(x + width / 2, peak_pred, width, label='ROM Predicted', color='#DD8452')

ax.set_ylabel('Peak von Mises Stress (MPa)')
ax.set_title(f'ROM Validation on Unseen Data (Last {n_test} Shapes)')
ax.set_xticks(x)
ax.set_xticklabels([f'Shape {n_train + i + 1}' for i in range(len(peak_true))])
ax.legend()
plt.tight_layout()
plt.show()