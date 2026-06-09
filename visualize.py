import numpy as np
import pyvista as pv
import os

print("1. Reading geometry file...")
points_path = "points.bin"
points_1d = np.fromfile(points_path, dtype=np.float64, offset=8)
nodes = points_1d.reshape((-1, 3))

print("2. Reading the first snapshot file (simulation data)...")
snapshots_dir = "Snapshots"
files = sorted(os.listdir(snapshots_dir))
first_file = [f for f in files if f.endswith(".bin")][0]
snapshot_path = os.path.join(snapshots_dir, first_file)

# Reading snapshot data
snap_data_1d = np.fromfile(snapshot_path, dtype=np.float64, offset=8)

# Converting to 3D vectors (each node has 3 values: x, y, z)
deformation_vectors = snap_data_1d.reshape((-1, 3))

# Calculating magnitude for coloring the geometry
deformation_magnitude = np.linalg.norm(deformation_vectors, axis=1)

print("3. Combining geometry and physical data...")
# Creating 3D model
cloud = pv.PolyData(nodes)

# Adding physical data to the geometry
cloud["Deformation"] = deformation_magnitude

# 4. Saving VTK file for ParaView visualization
vtk_filename = "connecting_rod_snapshot.vtk"
cloud.save(vtk_filename)
print(f"VTK file built successfully: {vtk_filename}")

print("4. Displaying the colored model...")
# Rendering 3D model with engineering colormap
cloud.plot(
    scalars="Deformation",
    cmap="jet",             # Classic engineering colormap (blue to red)
    point_size=5,
    background="white",     # White background for better visibility
    show_scalar_bar=True,   # Showing the color legend
)