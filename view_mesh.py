import trimesh
import numpy as np
from PIL import Image

# 1. Load the sphere
mesh = trimesh.load('base_sphere.obj')

# 2. Mathematical UV Projection (The Engineering Fix)
# We calculate the angle of each vertex to map it to a 2D plane
centers = mesh.vertices - mesh.center_mass
norms = np.linalg.norm(centers, axis=1)
azimuth = np.arctan2(centers[:, 0], centers[:, 2])
zenith = np.arccos(centers[:, 1] / norms)

# Map angles to 0-1 range for UV coordinates
u = (azimuth + np.pi) / (2 * np.pi)
v = zenith / np.pi
uv_generated = np.column_stack((u, v))

# 3. Apply the Texture
tex_image = Image.open('sphere_texture.jpg')
material = trimesh.visual.texture.SimpleMaterial(image=tex_image)

# Force the mesh to use our newly calculated UVs
mesh.visual = trimesh.visual.TextureVisuals(uv=uv_generated, material=material)

# 4. Show the result
print("--- 3D AI Studio: Final Render ---")
mesh.show()