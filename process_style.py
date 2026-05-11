import torch
from torchvision import transforms
from PIL import Image

def load_style_image(image_path):
    # AI models like 512x512 images best
    loader = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])
    
    image = Image.open(image_path).convert('RGB')
    # Add a 'batch' dimension (AI expects groups of images)
    image = loader(image).unsqueeze(0)
    return image

style_tensor = load_style_image("style.jpg")
print(f"Style Image converted to Tensor! Shape: {style_tensor.shape}")
print("This grid of numbers is what the Neural Network will 'study'.")