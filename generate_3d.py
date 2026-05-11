import torch
from shap_e.diffusion.sample import sample_latents
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.models.download import load_model, load_config
from shap_e.util.notebooks import decode_latent_mesh

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 1. Load the "Brain" (The 3D Generative Model)
# 'transmitter' is correct, but 'text300M' is the specific name for the text-to-3d model
xm = load_model('transmitter', device=device)
model = load_model('text300M', device=device)
diffusion = diffusion_from_config(load_config('diffusion'))

# 2. Define WHAT you want to create
# You can change this to "a sports car", "a cyber truck", etc.
prompt = "a high-end sports car"

print(f"Generating 3D model for: {prompt}...")

# 3. Generate the 3D "Latent" (The AI's thought)
latents = sample_latents(
    batch_size=1,
    model=model,
    diffusion=diffusion,
    guidance_scale=15.0,
    model_kwargs=dict(texts=[prompt]),
    progress=True
)

# 4. Convert that thought into a real 3D Mesh
mesh = decode_latent_mesh(xm, latents[0]).tri_mesh()

# 5. Save the result
with open("ai_generated_car.obj", "w") as f:
    mesh.write_obj(f)

print("Victory! AI has created 'ai_generated_car.obj'")