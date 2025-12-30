const express = require("express");
const multer = require("multer");
const { exec } = require("child_process");
const path = require("path");
const fs = require("fs");
const { SerialPort } = require('serialport');

const app = express();
const PORT = 3000;

/* ================= PATH CONFIG ================= */

const BTD_ROOT = path.join(__dirname, "..");
const PYTHON_SCRIPT = path.join(BTD_ROOT, "btdl.py");

const UPLOAD_DIR = path.join(__dirname, "uploads");
const PUBLIC_DIR = path.join(__dirname, "public");
const RANDOM_DIR = path.join(PUBLIC_DIR, "random");

/* ================= ENSURE DIRS ================= */

if (!fs.existsSync(UPLOAD_DIR)) fs.mkdirSync(UPLOAD_DIR);

/* ================= MIDDLEWARE ================= */

app.use(express.static(PUBLIC_DIR));
app.use(express.json());

/* ================= MULTER ================= */

const storage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, UPLOAD_DIR),
  filename: (req, file, cb) =>
    cb(null, Date.now() + "_" + file.originalname),
});

const upload = multer({ storage });

/* ================= ROUTES ================= */

/* ---- RANDOM IMAGES API ---- */
app.get("/api/random-images", (req, res) => {
  const folders = ["1", "2", "3"];
  const output = [];

  folders.forEach(folder => {
    const folderPath = path.join(RANDOM_DIR, folder);
    if (!fs.existsSync(folderPath)) return;

    const images = fs.readdirSync(folderPath)
      .filter(f => /\.(jpg|jpeg|png)$/i.test(f))
      .sort(() => 0.5 - Math.random())
      .slice(0, 2);

    images.forEach(img => {
      output.push(`/random/${folder}/${img}`);
    });
  });

  res.json(output);
});

/* ---- TEST ARDUINO ENDPOINT ---- */
app.get("/api/test-arduino", async (req, res) => {
  console.log("Testing Arduino connection...");
  
  try {
    // Test by running a simple Python script
    const testScript = `
import serial
import time

try:
    # Try to detect port
    import serial.tools.list_ports
    ports = list(serial.tools.list_ports.comports())
    print("Available ports:", [p.device for p in ports])
    
    # Try COM7 first, then others
    port_to_try = 'COM7'
    for p in ports:
        if 'COM7' in p.device:
            port_to_try = p.device
            break
    
    print(f"Trying port: {port_to_try}")
    
    ser = serial.Serial(port_to_try, 9600, timeout=2)
    time.sleep(2)
    
    print("Sending test commands...")
    
    # Test LED ON
    ser.write(b'1')
    time.sleep(1)
    print("Sent '1' - LED should be ON")
    
    # Test LED OFF
    ser.write(b'0')
    time.sleep(1)
    print("Sent '0' - LED should be OFF")
    
    ser.close()
    print("Test complete!")
    
except Exception as e:
    print(f"Error: {e}")
    `;

    exec(`python -c "${testScript.replace(/\n/g, '; ').replace(/"/g, '\\"')}"`, (error, stdout, stderr) => {
      console.log("Arduino Test Output:", stdout);
      console.log("Arduino Test Error:", stderr);
      
      res.json({
        success: !error,
        output: stdout,
        error: stderr,
        message: error ? "Arduino test failed" : "Arduino test successful"
      });
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Analyze an existing server image (random sample click)
app.post("/predict-from-path", (req, res) => {
  const { imagePath } = req.body;

  if (!imagePath) {
    return res.status(400).json({ error: "No image path provided" });
  }

  // Convert URL path to absolute file path
  const fullPath = path.join(PUBLIC_DIR, imagePath);

  console.log(`Running analysis on: ${fullPath}`);
  
  exec(`python "${PYTHON_SCRIPT}" "${fullPath}"`, (err, stdout, stderr) => {
    if (err) {
      console.error("Python script error:", stderr);
      return res.status(500).json({ error: stderr });
    }

    console.log("Python script output:", stdout);
    
    let result = "Unknown";
    if (stdout.includes("Brain tumor detected")) result = "Tumor";
    else if (stdout.includes("No tumor detected")) result = "No Tumor";
    else if (stdout.includes("No brain detected")) result = "No Brain";

    res.json({
      result,
      image: imagePath,
      timestamp: new Date().toLocaleString(),
      rawOutput: stdout
    });
  });
});

/* ---- PREDICTION API ---- */
app.post("/predict", upload.single("image"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "No image uploaded" });
  }

  const imagePath = req.file.path;
  console.log("📸 Uploaded:", imagePath);

  exec(`python "${PYTHON_SCRIPT}" "${imagePath}"`, (err, stdout, stderr) => {
    fs.unlink(imagePath, () => {}); // cleanup temp file

    if (err) {
      console.error(stderr);
      return res.status(500).json({ error: stderr });
    }

    console.log("Analysis output:", stdout);
    
    let result = "Unknown";
    if (stdout.includes("Brain tumor detected")) result = "Tumor Detected";
    else if (stdout.includes("No tumor detected")) result = "No Tumor";
    else if (stdout.includes("No brain detected")) result = "No Brain Detected";

    console.log("🧠 Result:", result);

    res.json({
      result,
      raw_output: stdout
    });
  });
});

/* ================= START ================= */

app.listen(PORT, async () => {
  const url = `http://localhost:${PORT}`;
  console.log(`🚀 Server running at ${url}`);
  console.log(`🔌 Arduino test endpoint: ${url}/api/test-arduino`);
  console.log(`📁 Upload endpoint: ${url}/predict`);

  try {
    const { default: open } = await import("open");
    open(url);
  } catch (error) {
    console.log(`Open browser manually: ${url}`);
  }
});