import numpy as np
import pandas as pd
from scipy.stats import qmc
import pyvista as pv

print("1. Reading parameter boundaries from the original DoE file...")
# Read the original file to find minimum and maximum parameters
df_original = pd.read_csv("Stress/doe.csv", sep=';')
param_names = df_original.columns[1:].tolist()
X_original = df_original.iloc[:, 1:].values

# Extract parameter boundaries
p_min = X_original.min(axis=0)
p_max = X_original.max(axis=0)
n_params = len(param_names)

print("2. Generating 1000 virtual samples using LHS algorithm...")
n_virtual = 1000
# Utilize Standard Latin Hypercube Sampling
sampler = qmc.LatinHypercube(d=n_params, seed=42)
sample_normalized = sampler.random(n=n_virtual) # Values between 0 and 1

# Scale normalized values to the actual physical boundaries
X_virtual = qmc.scale(sample_normalized, p_min, p_max)

print("3. Saving virtual dataset...")
df_virtual = pd.DataFrame(X_virtual, columns=param_names)
df_virtual.insert(0, 'ID', [f'virtual_shape_{i+1}' for i in range(n_virtual)])
output_file = "doe_virtual_1000.csv"
df_virtual.to_csv(output_file, index=False, sep=';')
print(f"File successfully saved: {output_file}")

print("4. Rendering 3D LHS distribution plot...")
# Select first 3 parameters for 3D visualization
x_data = sample_normalized[:, 0]
y_data = sample_normalized[:, 1]
z_data = sample_normalized[:, 2]

# Create point cloud for PyVista
points = np.column_stack((x_data, y_data, z_data))
cloud = pv.PolyData(points)
cloud["idx"] = z_data * 100

plotter = pv.Plotter()
plotter.add_mesh(cloud, render_points_as_spheres=True, point_size=15, cmap="viridis")
plotter.show_bounds(grid='front', location='outer', all_edges=True, xtitle="Param 1", ytitle="Param 2", ztitle="Param 3")
plotter.add_text("LHS Virtual Shapes Distribution", font_size=12)
plotter.show()