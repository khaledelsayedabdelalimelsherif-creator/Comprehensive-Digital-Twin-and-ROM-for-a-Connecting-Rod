import numpy as np
import pyvista as pv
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


print("1. Loading Geometry and Stress Data...")
points = np.fromfile("points.bin", dtype=np.float64)[1:].reshape(-1, 3)

snaps_dir = "Stress/Snapshots"
files = sorted([f for f in os.listdir(snaps_dir) if f.endswith(".bin") and "points" not in f],
               key=lambda x: int(x.split('_')[1].split('.')[0]))

stress_list = [compute_von_mises(read_counted_f64(os.path.join(snaps_dir, f))) for f in files]
S = np.column_stack(stress_list)

print("2. Performing SVD...")
mean_s = np.mean(S, axis=1, keepdims=True)
S0 = S - mean_s
U, _, _ = np.linalg.svd(S0, full_matrices=False)


# --- تابع رسم مودها ---
def plot_modes(start_mode, end_mode, filename):
    print(f"Rendering Modes {start_mode + 1} to {end_mode}...")
    plotter = pv.Plotter(shape=(3, 4), window_size=(1600, 1000), off_screen=True)

    for i in range(start_mode, end_mode):
        idx = i - start_mode
        row, col = idx // 4, idx % 4
        plotter.subplot(row, col)

        mesh = pv.PolyData(points)
        mesh["Mode_Value"] = U[:, i]

        plotter.add_text(f"Mode {i + 1}", font_size=12, color='black')
        plotter.add_mesh(mesh, scalars="Mode_Value", cmap="jet", show_scalar_bar=False)
        plotter.camera_position = 'iso'
        plotter.camera.zoom(1.2)

    plotter.set_background("white", all_renderers=True)
    plotter.screenshot(filename)
    print(f"   -> Saved {filename}")


# رسم 12 مود اول و 12 مود دوم
plot_modes(0, 12, 'POD_Modes_1_to_12.png')
plot_modes(12, 24, 'POD_Modes_13_to_24.png')