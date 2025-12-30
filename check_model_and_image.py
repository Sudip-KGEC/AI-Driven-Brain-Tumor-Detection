# check_model_and_image.py
import os
import sys
import torch
from torchvision import models, transforms, datasets
from torchvision.models import ResNet18_Weights
from PIL import Image

# ---------- CONFIG ----------
base_dir = r"C:\Users\amits\Desktop\BTD"
model_path = os.path.join(base_dir, "brain_classifier.pth")
image_folder = os.path.join(base_dir, "image_to_be_checked")
dataset_folder = os.path.join(base_dir, "dataset")  # optional: used if you kept training folders

# ---------- Helpers ----------
def find_first_image(folder):
    if not os.path.isdir(folder):
        return None
    exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    for f in os.listdir(folder):
        if f.lower().endswith(exts):
            return os.path.join(folder, f)
    return None

# ---------- Main ----------
if __name__ == "__main__":
    print("Base dir:", base_dir)
    print("Looking for model at:", model_path)
    print("Looking for images in:", image_folder)
    print()

    # Check model file
    if not os.path.isfile(model_path):
        print("ERROR: model file not found at:", model_path)
        print("Make sure brain_classifier.pth exists in the folder.")
        sys.exit(1)

    # Pick an image
    img_path = find_first_image(image_folder)
    if img_path is None:
        print("ERROR: No images found in folder:", image_folder)
        sys.exit(1)
    print("Selected image:", img_path)
    print()

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)
    print()

    # Load model (use weights argument to avoid deprecated warning)
    try:
        weights = ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
    except Exception:
        # fallback if torchvision version older
        model = models.resnet18(pretrained=True)

    import torch.nn as nn
    model.fc = nn.Linear(model.fc.in_features, 2)

    # Load state dict
    state_dict = torch.load(model_path, map_location=device)
    # Print some keys to confirm the file is valid
    print("State dict keys (first 15):", list(state_dict.keys())[:15])
    try:
        model.load_state_dict(state_dict)
    except Exception as e:
        print("Error loading state_dict into model:", e)
        print("You may have saved a different model architecture. Tell me how you trained it.")
        sys.exit(1)

    model = model.to(device)
    model.eval()
    print("Model loaded successfully.")
    print()

    # If dataset exists, show class_to_idx (helps determine which index is 'brain')
    if os.path.isdir(dataset_folder):
        train_folder = os.path.join(dataset_folder, "train")
        if os.path.isdir(train_folder):
            try:
                train_ds = datasets.ImageFolder(train_folder)
                print("Detected training dataset ImageFolder class_to_idx mapping:")
                print(train_ds.class_to_idx)  # e.g. {'brain': 0, 'non_brain': 1}
                print()
            except Exception as e:
                print("Could not read dataset/train with ImageFolder:", e)
                print()

    # Preprocess image using same transforms used for training
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    try:
        img = Image.open(img_path).convert('RGB')
    except Exception as e:
        print("Failed to open image:", e)
        sys.exit(1)

    tensor = transform(img).unsqueeze(0).to(device)

    # Forward pass and print probabilities
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy().flatten()
        print("Raw model outputs (logits):", outputs.cpu().numpy().flatten())
        print("Softmax probabilities for each class index:", probs)
        pred_idx = int(probs.argmax())
        print("Predicted class index:", pred_idx)
        print("Predicted probability (pred_idx): {:.6f}".format(probs[pred_idx]))
        print()

    # Quick sanity: also print mean/std/shape of the preprocessed tensor
    t = tensor.cpu().numpy()
    print("Preprocessed tensor shape:", t.shape)
    print("Tensor min/max/mean/std:", float(t.min()), float(t.max()), float(t.mean()), float(t.std()))
    print()

    print("If you see very small probabilities (e.g. 0.00), possible reasons:")
    print("- The model file isn't the classifier you trained (different arch or order).")
    print("- The class index for 'brain' may be 0 vs 1; check class_to_idx printed above.")
    print("- The training preprocessing differs (but we used Resize+ToTensor+ImageNet-norm).")
    print()
    print("Paste the entire output here and I'll tell you exactly what to change.")
