import numpy as np
import pyvista as pv
import os
import struct

def read_counted_f64(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        n_values = struct.unpack("<Q", raw)[0]
        return np.fromfile(f, dtype="<f8", count=n_values)

print("1. Loading Geometry Snapshots...")
geom_dir = "Snapshots"
files = sorted([f for f in os.listdir(geom_dir) if f.endswith(".bin") and "points" not in f], key=lambda x: int(x.split('_')[1].split('.')[0]))

S_geom = np.column_stack([read_counted_f64(os.path.join(geom_dir, f)) for f in files])

print("2. Executing POD to build Latent Base...")
mean_geom = np.mean(S_geom, axis=1, keepdims=True)
S0_geom = S_geom - mean_geom
U_geom, _, _ = np.linalg.svd(S0_geom, full_matrices=False)

# Select 10 modes for geometry (Optimal for smooth shape variance)
Ur_geom = U_geom[:, :10]

print("3. Projecting target shape and reconstructing...")
# Select the last unseen snapshot as target
target_shape = S_geom[:, -1]
target_centered = target_shape - mean_geom.flatten()

# Calculate Alpha coefficients and reconstruct
alpha = np.dot(Ur_geom.T, target_centered)
reconstructed_centered = np.dot(Ur_geom, alpha)
reconstructed_shape = reconstructed_centered + mean_geom.flatten()

print("4. Computing Point-to-Point Euclidean Distance...")
target_3d = target_shape.reshape((-1, 3))
recon_3d = reconstructed_shape.reshape((-1, 3))

# Calculate absolute spatial error
distances = np.linalg.norm(target_3d - recon_3d, axis=1)

print("5. Rendering Distance Map with PyVista...")
cloud = pv.PolyData(target_3d)
cloud["Reconstruction_Error"] = distances

plotter = pv.Plotter()
plotter.add_mesh(
    cloud,
    scalars="Reconstruction_Error",
    cmap="hot",
    point_size=5,
    show_scalar_bar=True,
    scalar_bar_args={'title': 'Error/Distance'}
)

plotter.add_text("Distance Map: Point-to-Point Error (Original vs Reconstructed)", position="upper_edge", font_size=12)
plotter.show()