import numpy as np
import pandas as pd
import pyvista as pv
from scipy.interpolate import RBFInterpolator
from scipy.stats import qmc  # اضافه شده برای تولید داده‌های LHS
import os
import struct


# ==========================================
# توابع کمکی جدید (Fatigue & Optimization)
# ==========================================

def estimate_fatigue_life(peak_stress):
    """ محاسبه عمر خستگی بر اساس تنش بیشینه """
    ultimate_strength = 600.0
    endurance_limit = 200.0
    if peak_stress <= endurance_limit:
        return "Infinite (Safe Design)"
    elif peak_stress >= ultimate_strength:
        return "0 Cycles (Immediate Failure!)"
    else:
        ratio = (peak_stress - endurance_limit) / (ultimate_strength - endurance_limit)
        cycles = 10 ** (8 - (4 * ratio))
        return f"{int(cycles):,} Cycles"


# ==========================================
# توابع خواندن داده‌ها (FEA/CAE)
# ==========================================

def read_counted_f64(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        n_values = struct.unpack("<Q", raw)[0]
        return np.fromfile(f, dtype="<f8", count=n_values)


def compute_von_mises(stress_array):
    """ Converts 6-component stress tensors into a single scalar von Mises stress. """
    s = stress_array.reshape(-1, 6)
    s_xx, s_yy, s_zz = s[:, 0], s[:, 1], s[:, 2]
    s_xy, s_yz, s_xz = s[:, 3], s[:, 4], s[:, 5]
    von_mises = np.sqrt(
        0.5 * ((s_xx - s_yy) ** 2 + (s_yy - s_zz) ** 2 + (s_zz - s_xx) ** 2 + 6 * (s_xy ** 2 + s_yz ** 2 + s_xz ** 2)))
    return von_mises


# ==========================================
# بارگذاری و پردازش داده‌ها
# ==========================================

print("1. Loading Design of Experiments (DoE) parameters...")
df = pd.read_csv("Stress/doe.csv", sep=';')
X_params = df.iloc[:, 1:].values
param_names = df.columns[1:].tolist()

print("2. Loading Geometry and Stress Snapshots...")
geom_dir = "Snapshots"
geom_files = sorted([f for f in os.listdir(geom_dir) if f.endswith(".bin") and "points" not in f],
                    key=lambda x: int(x.split('_')[1].split('.')[0]))
S_geom = np.column_stack([read_counted_f64(os.path.join(geom_dir, f)) for f in geom_files])

stress_dir = "Stress/Snapshots"
stress_files = sorted([f for f in os.listdir(stress_dir) if f.endswith(".bin") and "points" not in f],
                      key=lambda x: int(x.split('_')[1].split('.')[0]))

stress_list = []
for f in stress_files:
    raw_stress = read_counted_f64(os.path.join(stress_dir, f))
    vm_stress = compute_von_mises(raw_stress)
    stress_list.append(vm_stress)

S_stress = np.column_stack(stress_list)

print("3. Applying SVD (Geometry: 10 Modes, Stress: 24 Modes)...")
n_train = 70
X_train = X_params[:n_train]

# --- Geometry SVD ---
mean_geom = np.mean(S_geom[:, :n_train], axis=1, keepdims=True)
S0_geom = S_geom[:, :n_train] - mean_geom
U_g, _, _ = np.linalg.svd(S0_geom, full_matrices=False)
Ur_geom = U_g[:, :10]
alpha_geom = np.dot(Ur_geom.T, S0_geom).T

# --- Stress SVD ---
mean_stress = np.mean(S_stress[:, :n_train], axis=1, keepdims=True)
S0_stress = S_stress[:, :n_train] - mean_stress
U_s, _, _ = np.linalg.svd(S0_stress, full_matrices=False)
Ur_stress = U_s[:, :24]
alpha_stress = np.dot(Ur_stress.T, S0_stress).T

print("4. Training RBF Neural Networks...")
rbf_geom = RBFInterpolator(X_train, alpha_geom, kernel='linear')
rbf_stress = RBFInterpolator(X_train, alpha_stress, kernel='linear')

# ==========================================
# تولید داده‌های مجازی برای دکمه بهینه‌ساز (LHS)
# ==========================================
print("5. Generating 1000 LHS Virtual Samples for Auto-Optimization...")
p_min = X_params.min(axis=0)
p_max = X_params.max(axis=0)
sampler = qmc.LatinHypercube(d=len(param_names))
sample = sampler.random(n=1000)
lhs_params = qmc.scale(sample, p_min, p_max)

# ==========================================
# داشبورد گرافیکی دوقلوی دیجیتال
# ==========================================
# ==========================================
# 6. داشبورد گرافیکی دوقلوی دیجیتال (نسخه نهایی با قابلیت Export به ParaView)
# ==========================================
print("6. Initializing Professional Real-Time Digital Twin Dashboard...")

base_mesh = pv.PolyData(S_geom[:, 0].reshape((-1, 3)))
base_mesh["Stress"] = S_stress[:, 0]

plotter = pv.Plotter(window_size=[1400, 900])
plotter.set_background(color="#1a1a1a", top="#2c2c2c")
plotter.enable_anti_aliasing('ssaa')

# تنظیمات نوار رنگ افقی در پایین صفحه
sbar_kwargs = dict(
    title="von Mises Stress (MPa)",
    title_font_size=14,
    label_font_size=12,
    color="white",
    font_family="arial",
    shadow=True,
    position_x=0.35, position_y=0.03,
    width=0.3, height=0.06,
    n_labels=5,
    fmt="%.1f"
)

plotter.add_mesh(
    base_mesh,
    scalars="Stress",
    cmap="turbo",
    show_edges=False,
    lighting=True,
    smooth_shading=True,
    name="rod",
    scalar_bar_args=sbar_kwargs
)

current_params = {name: X_params.mean(axis=0)[i] for i, name in enumerate(param_names)}

plotter.add_text("CONNECTING ROD DIGITAL TWIN - Powered by ROM & AI",
                 position="upper_edge", font_size=12, color="#E0E0E0", font="arial")

# پنل اطلاعات در گوشه پایین سمت راست
plotter.add_text(
    "Peak von Mises Stress: -- MPa\nEstimated Fatigue Life: --",
    position="lower_right",
    font_size=12,
    color="#00FFAA",
    font="arial",
    name="info_text"
)


def update_dashboard(value, param_name):
    current_params[param_name] = value
    input_array = np.array([[current_params[name] for name in param_names]])

    pred_alpha_g = rbf_geom(input_array)
    pred_alpha_s = rbf_stress(input_array)

    new_geom = mean_geom.flatten()[:, None] + np.dot(Ur_geom, pred_alpha_g.T)
    new_stress = mean_stress.flatten()[:, None] + np.dot(Ur_stress, pred_alpha_s.T)

    base_mesh.points = new_geom.flatten().reshape((-1, 3))
    base_mesh["Stress"] = new_stress.flatten()

    peak_stress = np.max(base_mesh["Stress"])
    fatigue_res = estimate_fatigue_life(peak_stress)

    text_color = "#FF3333" if "Failure" in fatigue_res else "#00FFAA"

    plotter.add_text(
        f"Peak von Mises Stress: {peak_stress:.2f} MPa\nEstimated Fatigue Life: {fatigue_res}",
        position="lower_right",
        font_size=12,
        color=text_color,
        font="arial",
        name="info_text"
    )

    plotter.render()


def optimize_design(state):
    if not state:
        return
    print("Searching for optimal lightweight design using 1000 LHS points...")
    best_params = None
    min_volume = float('inf')
    pred_s_all = rbf_stress(lhs_params)

    for i in range(1000):
        new_stress = mean_stress.flatten()[:, None] + np.dot(Ur_stress, pred_s_all[i:i + 1].T)
        peak_stress = np.max(new_stress)
        if peak_stress <= 500.0:
            volume_proxy = np.sum(lhs_params[i])
            if volume_proxy < min_volume:
                min_volume = volume_proxy
                best_params = lhs_params[i]

    if best_params is not None:
        print("Optimal design found! Syncing UI sliders...")
        for j, name in enumerate(param_names):
            current_params[name] = best_params[j]
            slider_widgets[j].GetSliderRepresentation().SetValue(best_params[j])
        update_dashboard(current_params[param_names[0]], param_names[0])
    else:
        print("No safe design found under 500 MPa in LHS sample.")


# === تابع جدید برای گرفتن خروجی ParaView ===
# === تابع اصلاح‌شده برای گرفتن خروجی ParaView ===
def export_to_paraview(state):
    if state:
        filename = "Connecting_Rod_Export.vtp"  # <--- تغییر به vtp
        base_mesh.save(filename)
        print(f"\n✅ SUCCESS: 3D Model successfully exported to '{filename}'")
        print("   You can now open this file in ParaView for cinematic rendering!\n")

# دکمه جدید برای ParaView (با فرمت درست vtp)
plotter.add_checkbox_button_widget(
    export_to_paraview,
    value=False,
    color_on='#00AAFF',
    color_off='#555555',
    position=(20, 75),
    size=22
)
plotter.add_text("Export to ParaView (.vtp)", position=(55, 77), font_size=11, color="white", font="arial")

# دکمه بهینه‌ساز در گوشه پایین سمت چپ
plotter.add_checkbox_button_widget(
    optimize_design,
    value=False,
    color_on='#00FFAA',
    color_off='#FF3333',
    position=(20, 30),
    size=22
)
plotter.add_text("Auto-Optimize (Cost-Weight)", position=(55, 32), font_size=11, color="white", font="arial")

clean_names = [
    "Internal Edge Size",
    "Upper Outer Edge",
    "Curve Offset",
    "Rod Width",
    "Rod Thickness",
    "Big Eye Diameter",
    "Small Eye Diameter"
]

slider_widgets = []

for i, name in enumerate(param_names):
    slider_widget = plotter.add_slider_widget(
        callback=lambda value, n=name: update_dashboard(value, n),
        rng=[p_min[i], p_max[i]],
        value=current_params[name],
        title=clean_names[i],
        pointa=(0.02, 0.92 - i * 0.13),
        pointb=(0.22, 0.92 - i * 0.13),
        style="modern",
        color="white"
    )
    slider_widgets.append(slider_widget)

update_dashboard(current_params[param_names[0]], param_names[0])

plotter.show()