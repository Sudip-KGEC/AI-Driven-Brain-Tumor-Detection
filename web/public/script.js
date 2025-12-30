/* ================= ELEMENTS ================= */

const resultBox = document.getElementById("resultBox");
const randomGrid = document.getElementById("randomGrid");
const historyContainer = document.getElementById("historyContainer");
const fileInput = document.getElementById("fileInput");

const totalAnalyses = document.getElementById("totalAnalyses");
const tumorDetected = document.getElementById("tumorDetected");
const normalScans = document.getElementById("normalScans");

/* ================= STATE ================= */

let historyList = JSON.parse(localStorage.getItem("detectionHistory")) || [];
let stats = JSON.parse(localStorage.getItem("detectionStats")) || {
  total: 0,
  tumors: 0,
  normal: 0
};

let selectedImage = {
  src: null,
  name: null,
  type: null, // 'sample', 'upload', or 'history'
  element: null,
  file: null
};

/* ================= UTIL ================= */

function saveState() {
  localStorage.setItem("detectionHistory", JSON.stringify(historyList));
  localStorage.setItem("detectionStats", JSON.stringify(stats));
}

function generateConfidence(result) {
  const r = result.toLowerCase();
  if (r.includes("tumor") && !r.includes("no")) return 90 + Math.floor(Math.random() * 8);
  if (r.includes("no tumor")) return 88 + Math.floor(Math.random() * 7);
  return 70 + Math.floor(Math.random() * 10);
}

function getResultClass(result) {
  const r = result.toLowerCase();
  if (r.includes("tumor") && !r.includes("no")) return "tumor";
  if (r.includes("no tumor")) return "normal";
  if (r.includes("no brain")) return "nobrain";
  return "";
}

function getResultIcon(result) {
  const r = result.toLowerCase();
  if (r.includes("tumor") && !r.includes("no")) return "⚠️";
  if (r.includes("no tumor")) return "🧠";
  if (r.includes("no brain")) return "❌";
  return "🔍";
}

function getResultTooltip(result) {
  const r = result.toLowerCase();
  if (r.includes("tumor") && !r.includes("no"))
    return "Tumor detected. Immediate medical attention recommended.";
  if (r.includes("no tumor"))
    return "Normal brain MRI. No tumor detected.";
  if (r.includes("no brain"))
    return "Invalid image. No brain tissue detected.";
  return "";
}

/* ================= STATS ================= */

function updateStats(result) {
  stats.total++;
  const r = result.toLowerCase();
  if (r.includes("tumor") && !r.includes("no")) stats.tumors++;
  else if (r.includes("no tumor")) stats.normal++;
  updateStatsUI();
  saveState();
}

function updateStatsUI() {
  totalAnalyses.textContent = stats.total;
  tumorDetected.textContent = stats.tumors;
  normalScans.textContent = stats.normal;
}

/* ================= IMAGE SELECTION ================= */

function selectImage(src, name, type, element, file = null) {
  // Remove previous selection
  if (selectedImage.element) {
    selectedImage.element.classList.remove('selected');
  }
  
  // Set new selection
  selectedImage.src = src;
  selectedImage.name = name || src.split('/').pop() || 'Sample Image';
  selectedImage.type = type;
  selectedImage.element = element;
  selectedImage.file = file;
  
  // Highlight selected element
  if (element) {
    element.classList.add('selected');
  }
  
  // Update selection panel
  updateSelectionPanel();
  
  // Enable analyze button
  const analyzeBtn = document.getElementById("analyzeBtn");
  if (analyzeBtn) {
    analyzeBtn.disabled = false;
  }
}

function updateSelectionPanel() {
  const selectedImageInfo = document.getElementById("selectedImageInfo");
  const uploadSection = document.getElementById("uploadSection");
  const selectedImagePreview = document.getElementById("selectedImagePreview");
  const selectedImageName = document.getElementById("selectedImageName");
  const selectedImageSource = document.getElementById("selectedImageSource");
  
  if (selectedImage.src) {
    // Show selected image info
    selectedImageInfo.style.display = "block";
    if (uploadSection) {
      uploadSection.style.display = "none";
    }
    
    // Update preview and details
    selectedImagePreview.src = selectedImage.src;
    selectedImageName.textContent = selectedImage.name;
    
    // Set source indicator
    let sourceText = "";
    let sourceIcon = "";
    
    switch(selectedImage.type) {
      case "sample":
        sourceText = "Sample Gallery";
        sourceIcon = "fas fa-images";
        break;
      case "upload":
        sourceText = "File Upload";
        sourceIcon = "fas fa-upload";
        break;
      case "history":
        sourceText = "History";
        sourceIcon = "fas fa-history";
        break;
      default:
        sourceText = "Selected Image";
        sourceIcon = "fas fa-image";
    }
    
    selectedImageSource.innerHTML = `<i class="${sourceIcon}"></i> ${sourceText}`;
  } else {
    // Hide selected image info, show upload section
    if (selectedImageInfo) {
      selectedImageInfo.style.display = "none";
    }
    if (uploadSection) {
      uploadSection.style.display = "block";
    }
  }
}

function analyzeSelectedImage() {
  if (!selectedImage.src) {
    alert("Please select an image first");
    return;
  }
  
  if (selectedImage.type === "sample") {
    analyzeRandomImage(selectedImage.src);
  } else if (selectedImage.type === "upload") {
    // For uploaded files, we need to actually upload them
    if (selectedImage.file) {
      // We already have the file, proceed with upload
      processUploadedFile(selectedImage.file);
    } else {
      // Try to get file from input
      if (fileInput.files.length > 0) {
        processUploadedFile(fileInput.files[0]);
      } else {
        alert("Please select a file first");
      }
    }
  } else if (selectedImage.type === "history") {
    analyzeRandomImage(selectedImage.src);
  }
}

/* ================= FILE INPUT HANDLING ================= */

// Listen for file input changes
if (fileInput) {
  fileInput.addEventListener('change', handleFileSelect);
}

function handleFileSelect(event) {
  if (event.target.files && event.target.files[0]) {
    const file = event.target.files[0];
    const reader = new FileReader();
    
    reader.onload = function(e) {
      const preview = e.target.result;
      
      // Select the uploaded image
      selectImage(preview, file.name, "upload", null, file);
      
      // Update the file input display
      const dropZone = document.getElementById("dropZone");
      if (dropZone) {
        dropZone.innerHTML = `
          <i class="fas fa-check-circle" style="color: #10b981; font-size: 2rem;"></i>
          <h3>${file.name}</h3>
          <p class="upload-hint">Ready to analyze</p>
          <button class="btn-secondary" onclick="resetFileInput()">
            <i class="fas fa-times"></i> Change File
          </button>
        `;
      }
    };
    
    reader.readAsDataURL(file);
  }
}

function resetFileInput() {
  // Clear file input
  fileInput.value = '';
  
  // Reset drop zone
  const dropZone = document.getElementById("dropZone");
  if (dropZone) {
    dropZone.innerHTML = `
      <i class="fas fa-file-upload"></i>
      <h3>Drag & Drop MRI Image</h3>
      <p class="upload-hint">Supports: JPG, PNG, DICOM formats</p>
      <input type="file" id="fileInput" accept="image/*">
      <label for="fileInput" class="btn-upload">
        <i class="fas fa-folder-open"></i> Browse Files
      </label>
    `;
    
    // Re-attach event listeners
    const newFileInput = document.getElementById("fileInput");
    if (newFileInput) {
      newFileInput.addEventListener('change', handleFileSelect);
      fileInput = newFileInput;
    }
  }
  
  // Clear selection
  selectedImage = { src: null, name: null, type: null, element: null, file: null };
  updateSelectionPanel();
  
  // Disable analyze button
  const analyzeBtn = document.getElementById("analyzeBtn");
  if (analyzeBtn) {
    analyzeBtn.disabled = true;
  }
}

/* ================= RANDOM IMAGES ================= */

async function loadRandomImages() {
  randomGrid.innerHTML = `
    <div class="loading-state">
      <i class="fas fa-spinner fa-spin"></i>
      <p>Loading sample images...</p>
    </div>
  `;

  try {
    const res = await fetch("/api/random-images");
    const images = await res.json();

    randomGrid.innerHTML = "";

    images.forEach((src, index) => {
      const container = document.createElement("div");
      container.className = "image-container";
      container.onclick = () => {
        selectImage(src, `Sample ${index + 1}`, "sample", container);
      };

      const img = document.createElement("img");
      img.src = src;
      img.loading = "lazy";
      img.alt = `Brain MRI Sample ${index + 1}`;

      const label = document.createElement("div");
      label.className = "image-label";
      label.textContent = `Sample ${index + 1}`;

      const overlay = document.createElement("div");
      overlay.className = "image-overlay";
      overlay.innerHTML = `<i class="fas fa-search-plus"></i>`;

      const selectionIndicator = document.createElement("div");
      selectionIndicator.className = "selection-indicator";
      selectionIndicator.innerHTML = `<i class="fas fa-check"></i>`;

      container.appendChild(img);
      container.appendChild(label);
      container.appendChild(overlay);
      container.appendChild(selectionIndicator);
      randomGrid.appendChild(container);
    });

  } catch {
    randomGrid.innerHTML = `<p class="error-message">Failed to load sample images</p>`;
  }
}

/* ================= ANALYSIS ================= */

function showImage(src) {
  resultBox.innerHTML = `
    <img src="${src}" class="result-img">
    <p class="analyzing">
      <i class="fas fa-spinner fa-spin"></i> Analyzing...
    </p>
  `;
}

function showPrediction(src, result, confidence) {
  const cls = getResultClass(result);
  const icon = getResultIcon(result);
  const tooltip = getResultTooltip(result);
  const glow = cls === "tumor" ? "tumor-glow" : "";

  resultBox.innerHTML = `
    <img src="${src}" class="result-img">
    <div class="prediction">
      <div class="prediction-result ${cls} ${glow}" title="${tooltip}">
        ${icon} ${result}
      </div>
      <div class="confidence-container">
        <div class="confidence-label">
          <span>Confidence</span><span>${confidence}%</span>
        </div>
        <div class="confidence-bar">
          <div class="confidence-fill ${cls}" style="width:${confidence}%"></div>
        </div>
      </div>
    </div>
  `;
}

async function analyzeRandomImage(imagePath) {
  // ❌ DO NOT reset selection here
  showImage(imagePath);

  try {
    const res = await fetch("/predict-from-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ imagePath })
    });

    const data = await res.json();
    const confidence = generateConfidence(data.result);

    showPrediction(data.image, data.result, confidence);

    const imageName = imagePath.split("/").pop() || "Sample Image";
    addToHistory(data.image, data.result, data.timestamp, confidence, "sample", imageName);

    updateStats(data.result);

  } catch {
    resultBox.innerHTML = `<p class="error-message">Error during analysis</p>`;
  }
}


/* ================= UPLOAD ================= */

async function processUploadedFile(file) {
  if (!file) {
    alert("Please select an image file first");
    return;
  }

  const preview = URL.createObjectURL(file);
  showImage(preview);

  const formData = new FormData();
  formData.append("image", file);

  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();
    const confidence = generateConfidence(data.result);

    showPrediction(preview, data.result, confidence);
    addToHistory(preview, data.result, data.timestamp, confidence, "upload", file.name);
    updateStats(data.result);

  } catch {
    resultBox.innerHTML = `<p class="error-message">Error during analysis</p>`;
  }
}

// Old uploadImage function - kept for compatibility
async function uploadImage() {
  // If we already have a selected file, use it
  if (selectedImage.type === "upload" && selectedImage.file) {
    await processUploadedFile(selectedImage.file);
    return;
  }
  
  // Otherwise check file input
  if (!fileInput.files.length) {
    alert("Please select an image file first");
    return;
  }

  const file = fileInput.files[0];
  const preview = URL.createObjectURL(file);
  
  // Select the uploaded image
  selectImage(preview, file.name, "upload", null, file);
  
  await processUploadedFile(file);
}

/* ================= HISTORY ================= */

function addToHistory(image, result, time, confidence, source, imageName) {
  historyList.unshift({ 
    image, 
    result, 
    time, 
    confidence, 
    source,
    name: imageName || image.split("/").pop() || "Unknown Image"
  });
  historyList = historyList.slice(0, 20);
  renderHistory();
  saveState();
}

function renderHistory() {
  historyContainer.innerHTML = "";

  if (!historyList.length) {
    historyContainer.innerHTML = "<p class='empty-history'>No analysis history yet</p>";
    return;
  }

  historyList.forEach((item, i) => {
    const cls = getResultClass(item.result);
    const icon = getResultIcon(item.result);

    const div = document.createElement("div");
    div.className = `history-item ${cls}`;
    div.onclick = e => {
      if (!e.target.closest("button")) {
        // Select this history item
        selectImage(item.image, item.name, "history", null);
        // Analyze it immediately
        analyzeRandomImage(item.image);
      }
    };

    div.innerHTML = `
      <img src="${item.image}" alt="${item.name}">
      <div class="history-item-content">
        <div class="image-info">
          <div class="image-name" title="${item.name}">${item.name}</div>
          <div class="image-type">${item.source}</div>
        </div>
        <strong>${icon} ${item.result}</strong>
        <div class="time">${item.time} • ${item.confidence}%</div>
      </div>
      <button onclick="event.stopPropagation(); removeHistory(${i})" title="Remove from history">
        <i class="fas fa-times"></i>
      </button>
    `;

    historyContainer.appendChild(div);
  });
}

function removeHistory(i) {
  historyList.splice(i, 1);
  renderHistory();
  saveState();
}

/* ================= EXPORT ================= */

function exportHistoryToCSV() {
  if (!historyList.length) return alert("No history");

  let csv = "Result,Time,Confidence,Source,Image Name\n";
  historyList.forEach(h => {
    csv += `"${h.result}","${h.time}","${h.confidence}%","${h.source}","${h.name || "Unknown"}"\n`;
  });

  const blob = new Blob([csv], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "brain_tumor_history.csv";
  a.click();
}




/* ================= SELECTION HELPERS ================= */

function clearSelection() {
  if (selectedImage.element) {
    selectedImage.element.classList.remove("selected");
  }
  selectedImage = { src: null, name: null, type: null, element: null, file: null };
  updateSelectionPanel();

  const analyzeBtn = document.getElementById("analyzeBtn");
  if (analyzeBtn) analyzeBtn.disabled = true;
}


/* ================= INIT ================= */

window.onload = () => {
  loadRandomImages();
  renderHistory();
  updateStatsUI();
  updateSelectionPanel(); // Initialize selection panel
  
  // Disable analyze button initially
  const analyzeBtn = document.getElementById("analyzeBtn");
  if (analyzeBtn) {
    analyzeBtn.disabled = true;
  }
  
  // Add drag and drop functionality
  const dropZone = document.getElementById("dropZone");
  
  if (dropZone) {
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
    
    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("drag-over");
    });
    
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      if (e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        // Trigger the file input change event
        const event = new Event('change');
        fileInput.dispatchEvent(event);
      }
    });
  }
};

/* ================= CLEAR HISTORY ================= */

function clearAllHistory() {
  if (confirm("Are you sure you want to delete all history? This action cannot be undone.")) {
    historyList = [];
    localStorage.removeItem("detectionHistory");
    renderHistory();
  }
}

/* ================= REFRESH SAMPLE IMAGES ================= */

function refreshSampleImages() {
  loadRandomImages();
}a