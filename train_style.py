import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torchvision import transforms
from PIL import Image

# 1. Setup Device (Use GPU if you have one, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load Model & Style
vgg = models.vgg19(weights='DEFAULT').features.to(device).eval()
def prep_image(path):
    img = Image.open(path).convert('RGB')
    transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    return transform(img).unsqueeze(0).to(device)

style_img = prep_image("style.jpg")

# 3. Gram Matrix Function (The Style 'DNA' Calculator)
def gram_matrix(input):
    a, b, c, d = input.size() 
    features = input.view(a * b, c * d)
    G = torch.mm(features, features.t()) 
    return G.div(a * b * c * d)

# 4. Get Target Style Features
style_layers = {'1', '6', '11', '20'}
style_targets = {}
x = style_img
with torch.no_grad(): # Disable gradient tracking for the reference image
    for name, layer in vgg._modules.items():
        x = layer(x)
        if name in style_layers:
            # WE ADD .detach() HERE
            style_targets[name] = gram_matrix(x).detach()

# 5. Create a "Blank Canvas" Texture
# Start as random noise, we will modify this over time.
# WE MOVE THIS to the correct device!
target_texture = torch.randn(1, 3, 256, 256, device=device, requires_grad=True)

# Important: Tell the optimizer to watch THIS specific canvas
optimizer = optim.Adam([target_texture], lr=0.02)

print("Starting Neural Style Evolution...")
for i in range(101): # Bumped up the steps for better art
    optimizer.zero_grad()
    
    # --- The Fix happens here ---
    # We force PyTorch to evaluate everything using ONLY the target_texture
    style_loss = 0
    y = target_texture # Start with the canvas
    
    # Move through the pre-trained brain without creating NEW memory graphs
    for name, layer in vgg._modules.items():
        y = layer(y)
        if name in style_layers:
            target_gram = gram_matrix(y)
            style_loss += torch.mean((target_gram - style_targets[name])**2)
    
    # 2. Calculate the 'fix' (the backpropagation)
    style_loss.backward() # This will only modify target_texture
    
    # 3. Apply the fix
    optimizer.step()
    
    if i % 20 == 0:
        print(f"Step {i}: Style Loss = {style_loss.item():.6f}")

# ... (Step 6 save function remains the same) ...

# 6. Save the final texture
final_img = target_texture.squeeze(0).cpu().detach()
final_img = transforms.ToPILImage()(final_img)
final_img.save("sphere_texture.jpg")
print("Optimization Complete! Texture saved as sphere_texture.jpg")