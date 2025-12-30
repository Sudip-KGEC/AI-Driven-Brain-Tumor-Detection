# diagnose_brain_detection.py
import os, glob, shutil, csv, time
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torchvision.models import ResNet18_Weights
from skimage.metrics import structural_similarity as ssim  # pip install scikit-image
import pandas as pd

# ---------- CONFIG ----------
BASE_DIR = r"C:\Users\007\Desktop\BTD"
MODEL_PATH = os.path.join(BASE_DIR, "brain_classifier.pth")
IMAGE_FOLDER = os.path.join(BASE_DIR, "image_to_be_checked")
DATASET_FOLDER = os.path.join(BASE_DIR, "dataset")  # optional (train/brain used for template)
OUT_CSV = os.path.join(BASE_DIR, "diagnosis.csv")
FAILED_DIR = os.path.join(BASE_DIR, "failed_images")

# thresholds (tune later)
BRAIN_PROB_THRESHOLD = 0.80
SSIM_THRESHOLD = 0.35
MEAN_INTENSITY_MIN = 10
MEAN_INTENSITY_MAX = 240

TENSOR_SIZE = (224, 224)

# ---------- HELPERS ----------
def list_images(folder):
    exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(exts)]

def load_classifier(model_path, device='cpu'):
    try:
        weights = ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
    except Exception:
        model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model

def build_mean_brain_template(brain_folder, size=TENSOR_SIZE):
    if not os.path.isdir(brain_folder):
        return None
    files = [os.path.join(brain_folder, f) for f in os.listdir(brain_folder)
             if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff'))]
    if not files:
        return None
    acc = None; cnt = 0
    for p in files:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        r = cv2.resize(img, size)
        fimg = r.astype(np.float32) / 255.0
        if acc is None:
            acc = fimg
        else:
            acc += fimg
        cnt += 1
    if cnt == 0:
        return None
    return (acc / cnt).astype(np.float32)

def preprocess_pil_for_net(pil_img, device='cpu'):
    transform = transforms.Compose([
        transforms.Resize(TENSOR_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return transform(pil_img).unsqueeze(0).to(device)

# ---------- MAIN ----------
def main():
    if not os.path.isfile(MODEL_PATH):
        print("Model not found at", MODEL_PATH); return
    imgs = list_images(IMAGE_FOLDER)
    if not imgs:
        print("No images in", IMAGE_FOLDER); return

    os.makedirs(FAILED_DIR, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_classifier(MODEL_PATH, device)

    # detect class mapping if dataset/train exists
    brain_class_index = None
    try:
        train_folder = os.path.join(DATASET_FOLDER, "train")
        if os.path.isdir(train_folder):
            ds = datasets.ImageFolder(train_folder)
            mapping = ds.class_to_idx
            print("Detected class_to_idx mapping:", mapping)
            if 'brain' in mapping:
                brain_class_index = mapping['brain']
    except Exception:
        pass

    mean_brain = build_mean_brain_template(os.path.join(DATASET_FOLDER, "train", "brain"), size=TENSOR_SIZE)
    if mean_brain is not None:
        print("Built mean brain template (size {})".format(mean_brain.shape))
    else:
        print("No mean brain template available. SSIM checks will be skipped.")

    rows = []
    for p in imgs:
        fname = os.path.basename(p)
        # read image
        img_cv = cv2.imread(p)
        if img_cv is None:
            print("Could not read", p); continue
        img_gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        mean_int = float(np.mean(img_gray)); std_int = float(np.std(img_gray))
        h,w = img_cv.shape[:2]

        # classifier prob
        pil_img = Image.open(p).convert('RGB')
        tensor = preprocess_pil_for_net(pil_img, device)
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy().flatten()
        if brain_class_index is not None:
            brain_prob = float(probs[brain_class_index])
        else:
            brain_prob = float(probs.max())  # fallback

        # ssim
        ssim_val = None
        if mean_brain is not None:
            inp = cv2.resize(img_gray, TENSOR_SIZE).astype(np.float32)/255.0
            try:
                ssim_val = float(ssim(mean_brain, inp, data_range=1.0))
            except Exception:
                ssim_val = None

        # checks
        mean_ok = (MEAN_INTENSITY_MIN <= mean_int <= MEAN_INTENSITY_MAX)
        prob_ok = (brain_prob >= BRAIN_PROB_THRESHOLD)
        ssim_ok = (ssim_val is None) or (ssim_val >= SSIM_THRESHOLD)
        decision = mean_ok and prob_ok and ssim_ok

        rows.append({
            'filename': fname,
            'path': p,
            'height': h, 'width': w,
            'mean_intensity': mean_int, 'std_intensity': std_int,
            'brain_prob': brain_prob,
            'ssim_vs_mean': ssim_val if ssim_val is not None else '',
            'mean_ok': mean_ok,
            'prob_ok': prob_ok,
            'ssim_ok': ssim_ok,
            'final_decision_is_brain': decision
        })

        if not decision:
            # copy to failed dir for manual inspection
            dest = os.path.join(FAILED_DIR, fname)
            shutil.copy2(p, dest)

    # save csv
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print("Wrote", OUT_CSV)
    print("Failed images copied to", FAILED_DIR)
    # print summary
    total = len(rows)
    passed = df['final_decision_is_brain'].sum()
    failed = total - passed
    print(f"Total images: {total}, Passed: {passed}, Failed: {failed}")
    print("Open diagnosis.csv to inspect per-file metrics and decide next steps.")

if __name__ == "__main__":
    main()
