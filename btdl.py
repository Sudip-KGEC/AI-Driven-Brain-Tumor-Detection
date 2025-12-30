# python btdl.py <image_path>
import os
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from skimage.metrics import structural_similarity as ssim
import serial

# ---------------- CONFIG ----------------
BASE_DIR = r"C:\Users\007\Desktop\BTD"
MODEL_PATH = os.path.join(BASE_DIR, "brain_classifier.pth")
DATASET_FOLDER = os.path.join(BASE_DIR, "dataset")

ARDUINO_PORT = 'COM7'
ARDUINO_BAUD = 9600

# thresholds config
BRAIN_PROB_THRESHOLD = 0.85
SSIM_THRESHOLD = 0.07
COMBINED_WEIGHT_CLASS = 0.45
COMBINED_WEIGHT_FEATURE = 0.40
COMBINED_WEIGHT_SSIM = 0.15
COMBINED_THRESHOLD = 0.82
FEATURE_SIM_MIN_FOR_BRAIN = 0.80
FEATURE_SIM_MIN_FOR_TUMOR = 0.82
MEAN_INTENSITY_MIN = 5
MEAN_INTENSITY_MAX = 250

ERODE_PIX = 10
MIN_COMPONENT_AREA = 500

METHOD_THRESHOLDS = {
    'clahe_otsu': {'abs': 12000, 'rel': 0.25},
    'tophat'   : {'abs': 6000,  'rel': 0.08},
    'dog'      : {'abs': 3000,  'rel': 0.03},
}
FALLBACK_OTSUTHRESH = {'abs': 20000, 'rel': 0.35}
MIN_SENSITIVE_METHODS_TO_AGREE = 2

# ---------------- Serial helper ----------------
class Arduino:
    def __init__(self, port, baud=9600):
        self.port = port
        self.baud = baud
        self.ser = None
        print(f"[SER] Initializing Arduino on {port}")

    def open(self):
        if self.ser is None:
            try:
                self.ser = serial.Serial(self.port, self.baud, timeout=1)
                time.sleep(3)  # allow Arduino to reset
                self.ser.reset_input_buffer()
                print(f"[SER] Connected to {self.port}")
                
                # Test communication
                self.ser.write(b'0')
                time.sleep(0.1)
                print("[SER] Test signal '0' sent (LED OFF)")
            except Exception as e:
                print(f"[SER] ERROR: {e}")
                self.ser = None
                return False
        return True

    def send(self, cmd):
        if self.ser:
            try:
                print(f"[SER] Sending command: {cmd}")
                self.ser.write(cmd)
                self.ser.flush()
                
                # Wait a bit for Arduino to process
                time.sleep(0.2)
                
                # Try to read response
                if self.ser.in_waiting:
                    response = self.ser.readline().decode('utf-8', errors='ignore').strip()
                    print(f"[SER] Arduino response: {response}")
            except Exception as e:
                print(f"[SER] Send error: {e}")
        else:
            print(f"[SER] No connection to send: {cmd}")

    def close(self):
        if self.ser:
            try:
                self.ser.write(b'0')  # Turn LED off before closing
                time.sleep(0.1)
                self.ser.close()
            except:
                pass
            self.ser = None
            print("[SER] Connection closed")

# ---------------- Utility functions ----------------
def load_classifier(model_path, device):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    return model

def build_mean_brain_template(folder, size=(224,224), max_images=400):
    imgs = []
    if not os.path.isdir(folder):
        return None
    for f in os.listdir(folder)[:max_images]:
        if f.lower().endswith(('.png','.jpg','.jpeg')):
            im = cv2.imread(os.path.join(folder,f), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                imgs.append(cv2.resize(im,size))
    if not imgs:
        return None
    return np.mean(np.stack(imgs), axis=0).astype(np.float32) / 255.0

def template_to_roi(template, thr=0.2):
    if template is None:
        return np.ones((224,224), np.uint8)*255
    mask = (template > thr).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    mask = cv2.erode(mask, np.ones((3,3),np.uint8), iterations=ERODE_PIX)
    return mask

def clean_mask(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_COMPONENT_AREA:
            out[labels == i] = 255
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))

def otsu_mask(gray):
    _, m = cv2.threshold(cv2.GaussianBlur(gray,(7,7),0),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return m

def clahe_otsu_mask(gray):
    cl = cv2.createCLAHE(2.0,(8,8)).apply(gray)
    _, m = cv2.threshold(cl,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return m

def tophat_mask(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))
    t = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _, m = cv2.threshold(t, int(np.percentile(t,90)*0.5),255,cv2.THRESH_BINARY)
    return m

def dog_mask(gray):
    g1 = cv2.GaussianBlur(gray,(3,3),1)
    g2 = cv2.GaussianBlur(gray,(11,11),5)
    d = cv2.subtract(g1,g2)
    d = cv2.normalize(d,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(d, int(np.mean(d)+0.5*np.std(d)),255,cv2.THRESH_BINARY)
    return m

# ---------------- MAIN ----------------
def main():
    # ----- IMAGE FROM NODE -----
    if len(sys.argv) < 2:
        print("Status: {No image provided}")
        return

    img_path = sys.argv[1]

    if not os.path.isfile(img_path):
        print("Status: {Invalid image path}")
        return

    print("Processing:", img_path)

    # ----- Arduino Connection -----
    ar = None
    try:
        ar = Arduino(ARDUINO_PORT, ARDUINO_BAUD)
        if ar.open():
            print("[SER] Arduino connection established")
        else:
            print("[SER] Failed to connect to Arduino, continuing without it")
            ar = None
    except Exception as e:
        print(f"[SER] Arduino init error: {e}, continuing without it")
        ar = None

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    if not os.path.isfile(MODEL_PATH):
        print("Status: {No brain detected}")
        if ar:
            ar.send(b'2')
            ar.close()
        return

    model = load_classifier(MODEL_PATH, device)
    template = build_mean_brain_template(os.path.join(DATASET_FOLDER,"train","brain"))
    roi_224 = template_to_roi(template)

    pil = Image.open(img_path).convert('RGB')
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    with torch.no_grad():
        logits = model(tf(pil).unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    brain_prob = float(probs[0])
    mean_intensity = float(np.mean(gray))
    ssim_val = float(ssim(template, cv2.resize(gray,(224,224))/255.0, data_range=1.0)) if template is not None else 0

    print(f"Brain Probability: {brain_prob:.3f}")
    print(f"Mean Intensity: {mean_intensity:.1f}")
    print(f"SSIM Value: {ssim_val:.3f}")

    brain_detected = (
        brain_prob >= BRAIN_PROB_THRESHOLD and
        SSIM_THRESHOLD <= ssim_val and
        MEAN_INTENSITY_MIN <= mean_intensity <= MEAN_INTENSITY_MAX
    )

    if not brain_detected:
        print("Status: {No brain detected}")
        if ar:
            ar.send(b'2')
            ar.close()
        return

    print("Brain detected, checking for tumor...")
    
    roi_full = cv2.resize(roi_224,(gray.shape[1],gray.shape[0]))
    brain_area = int(np.sum(roi_full==255))

    methods = {
        'clahe_otsu': clahe_otsu_mask,
        'tophat': tophat_mask,
        'dog': dog_mask,
    }

    passed = []
    for name, fn in methods.items():
        raw = fn(gray)
        masked = cv2.bitwise_and(raw, raw, mask=(roi_full//255).astype(np.uint8))
        cleaned = clean_mask(masked)
        white = int(np.sum(cleaned==255))
        rel = white / brain_area if brain_area > 0 else 0
        th = METHOD_THRESHOLDS[name]
        if white >= th['abs'] and rel >= th['rel']:
            passed.append(name)
        print(f"  {name}: white={white}, rel={rel:.3f}, passed={white >= th['abs'] and rel >= th['rel']}")

    tumor_detected = len(passed) >= MIN_SENSITIVE_METHODS_TO_AGREE
    print(f"Methods passed: {passed} ({len(passed)}/{MIN_SENSITIVE_METHODS_TO_AGREE})")

    if tumor_detected:
        print("Status: {Brain tumor detected}")
        if ar:
            print("[SER] Sending '1' to Arduino (LED ON)")
            ar.send(b'1')
            time.sleep(0.5)  # Keep LED on for a bit
    elif not brain_detected:
        print("Status: {No brain detected}")
        if ar:
            ar.send(b'2')
    else:
        print("Status: {No tumor detected}")
        if ar:
            ar.send(b'0')

    # Keep LED on for a moment if tumor detected
    if tumor_detected and ar:
        time.sleep(1)
    
    if ar:
        ar.close()
    print("Analysis complete")

if __name__ == "__main__":
    main()