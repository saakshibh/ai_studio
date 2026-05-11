# AI-Driven 3D Generative Pipeline 🚀

### **Project Status: Core Engineering & Environment Setup**
This project explores the automation of 3D asset creation using **Latent Diffusion Models**. Instead of manual 3D modeling, this system uses AI to reconstruct complex geometries (like vehicles) from high-level prompts.

## **Technical Highlights**
* **Generative Engine:** Orchestrated OpenAI's `Shap-E` research model for text-to-mesh reconstruction.
* **Infrastructure:** Configured a robust local Python environment (`venv`) to handle 3.8GB+ of neural network weights.
* **Optimization:** Resolved complex dependency conflicts involving `torch`, `PyYAML`, and `ipywidgets` for a non-notebook CLI environment.
* **Pipeline Logic:** Developed a unified script to bridge the gap between AI latent spaces and standard `.obj` mesh formats.

## **Planned Architecture**
1. **Inference:** Generate 3D point clouds and meshes from text prompts using `text300M` model.
2. **Post-Processing:** Apply Neural Style Transfer to generated meshes for custom texturing.
3. **Showroom Viewer:** An automated 360-degree rotation script to visualize assets in real-time.

## **Tech Stack**
- **Language:** Python
- **AI Frameworks:** PyTorch, Shap-E
- **3D Tools:** Trimesh, NumPy
