import numpy as np
import matplotlib.pyplot as plt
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

print("1. Loading Stress Data for POD Energy Analysis...")
snaps_dir = "Stress/Snapshots"
files = sorted([f for f in os.listdir(snaps_dir) if f.endswith(".bin") and "points" not in f],
               key=lambda x: int(x.split('_')[1].split('.')[0]))

stress_list = []
for f in files:
    raw_stress = read_counted_f64(os.path.join(snaps_dir, f))
    vm_stress = compute_von_mises(raw_stress)
    stress_list.append(vm_stress)

# ماتریس اسنپ‌شات‌ها
S = np.column_stack(stress_list)

print("2. Performing SVD to calculate energy...")
mean_s = np.mean(S, axis=1, keepdims=True)
S0 = S - mean_s

# محاسبه SVD
U, Sigma, Vt = np.linalg.svd(S0, full_matrices=False)

print("3. Calculating Cumulative Energy...")
eigenvalues = Sigma ** 2
total_energy = np.sum(eigenvalues)
cumulative_energy = np.cumsum(eigenvalues) / total_energy

print("4. Generating Plot...")
plt.figure(figsize=(10, 6))

# رسم نمودار انرژی تجمعی
plt.plot(range(1, len(cumulative_energy) + 1), cumulative_energy, marker='o', linestyle='-', color='#2c3e50', linewidth=2, markersize=5)

# خطوط راهنما برای نشان دادن منطق انتخاب 24 مود
plt.axhline(y=0.9999, color='red', linestyle='--', alpha=0.7, label='99.99% Energy Threshold')
plt.axvline(x=24, color='orange', linestyle='-.', alpha=0.8, label='24 Modes (Selected for Peak Stress)')
plt.axvline(x=12, color='green', linestyle=':', alpha=0.8, label='12 Modes (Baseline)')

# تنظیمات ظاهری نمودار
plt.title('POD Cumulative Energy Retention (Von Mises Stress)', fontsize=14, fontweight='bold')
plt.xlabel('Number of POD Modes', fontsize=12)
plt.ylabel('Cumulative Energy Fraction', fontsize=12)
plt.xlim(0, 40) # زوم روی 40 مود اول
plt.ylim(0.85, 1.01)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='lower right', fontsize=10)
plt.tight_layout()

# ذخیره عکس
plt.savefig('POD_Energy_Retention.png', dpi=300)
print("Plot successfully saved as 'POD_Energy_Retention.png'")

plt.show()