import trimesh
import numpy as np

# 1. Create a simple 3D sphere
# 'subdivisions=2' makes it look a bit blocky/low-poly (cool for style transfer!)
mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)

# 2. Print details about our object
print(f"Mesh Created!")
print(f"Number of Vertices (Points): {len(mesh.vertices)}")
print(f"Number of Faces (Triangles): {len(mesh.faces)}")

# 3. Export it so we can see it later
mesh.export('base_sphere.obj')
print("Successfully saved as 'base_sphere.obj'")