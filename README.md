# Cat vs Dog Classifier - Design Document

## Executive Summary

This document describes the design and architecture of a **real-time cat vs. dog image classification web service** powered by TensorFlow Lite and a Flask backend. The service provides a modern, responsive web interface for webcam capture or file upload with local CPU-based inference.

---

## 1. Quick Start Guide

### Running Locally (CPU)

````bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Flask server
python run_local.py

# 4. Open browser
# Visit: http://localhost:5001
````

---

## 2. System Architecture

### 2.1 High-Level Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     User Browser                             │
│  (HTML/CSS/JS Frontend - Responsive Web UI)                 │
└────────────────────┬────────────────────────────────────────┘
                     │ HTTP/JSON
┌────────────────────▼────────────────────────────────────────┐
│              Flask Web Server (run_local.py)                │
│  • REST API endpoints (/api/classify, /api/stats)           │
│  • Serves static HTML/JavaScript                            │
│  • Request validation & error handling                      │
└────────────────────┬────────────────────────────────────────┘
                     │ Image data
┌────────────────────▼────────────────────────────────────────┐
│         TFLite Model Inference Engine                        │
│  • Runs on local CPU                                        │
│  • Input: 224×224 RGB image (normalized 0-1)               │
│  • Output: [cat_score, dog_score] probabilities             │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│         SQLite Database (results.db)                         │
│  • Stores: timestamp, prediction, confidence, scores        │
│  • Used for: statistics & result history                    │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Component Details

#### **Frontend (static/index.html)**

- **Framework**: Vanilla JavaScript (no external dependencies)
- **Features**:
  - 📷 Webcam capture with browser's MediaDevices API
  - 📁 Drag-and-drop file upload
  - 📊 Real-time result display with confidence visualization
  - 📈 Live statistics dashboard (auto-refresh every 30s)
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Error Handling**: User-friendly error messages

#### **Backend (run_local.py)**

- **Framework**: Flask (lightweight, CPU-compatible)
- **Key Dependencies**:
  - `opencv-python`: Image processing (resize, color conversion)
  - `pillow`: Image I/O
  - `numpy`: Tensor operations
  - `tensorflow` or `ai-edge-litert`: TFLite interpreter
- **Endpoints**:
  - `GET /` - Serve frontend HTML
  - `POST /api/classify` - Inference endpoint
  - `GET /api/stats` - Aggregated statistics
  - `GET /health` - Health check
- **Threading/Concurrency**: SQLite access protected by locks for thread safety

#### **Model (models/model.tflite)**

- **Architecture**: Pre-trained MobileNet (224×224 input)
- **Output Format**: `[cat_probability, dog_probability]` (0-1 range)
- **Inference Time**: ~500ms-2s (CPU)

#### **Database (results.db)**

- **Schema**:
  ```sql
  classifications (
    id INTEGER PRIMARY KEY,
    timestamp DATETIME,
    prediction TEXT,        -- "cat" or "dog"
    confidence REAL,        -- 0-1
    dog_score REAL,         -- 0-1
    cat_score REAL          -- 0-1
  )
  ```
- **Purpose**: Track classification history for analytics

---

## 3. Model Input/Output Specification

### 3.1 Input Format

| Attribute         | Value                             |
| ----------------- | --------------------------------- |
| **Shape**         | (1, 224, 224, 3) - Batch size 1   |
| **Data Type**     | float32                           |
| **Value Range**   | [0.0, 1.0] (normalized)           |
| **Color Space**   | RGB                               |
| **Preprocessing** | Bilinear resize, normalize by 255 |

### 3.2 Output Format

| Index          | Meaning         | Example |
| -------------- | --------------- | ------- |
| `output[0][0]` | Cat probability | 0.9910  |
| `output[0][1]` | Dog probability | 0.0090  |

**Interpretation**:

- Draw from the argmax (whichever score is highest)
- Confidence = max(dog_score, cat_score)
- Use confidence threshold (optional) to reject uncertain predictions

### 3.3 Image Processing Pipeline

```python
# 1. Load image (PIL or OpenCV)
image = cv2.imread("dog.jpg")  # BGR format

# 2. Convert to RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 3. Resize to 224×224
resized = cv2.resize(image_rgb, (224, 224), cv2.INTER_CUBIC)

# 4. Normalize to [0, 1]
normalized = resized.astype(np.float32) / 255.0

# 5. Add batch dimension
input_tensor = np.expand_dims(normalized, 0)  # Shape: (1, 224, 224, 3)

# 6. Infer
interpreter.set_tensor(input_details[0]['index'], input_tensor)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
```

---

## 4. Local Development

### 4.1 Setup

**Pros**:

- No GPU required
- Easy setup
- Good for development and testing

**Cons**:

- Slower inference (~0.5-2s per image)
- Single-threaded processing

**Setup**:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python run_local.py
```

---

## 5. Public API Documentation

### Endpoint: `POST /api/classify`

Classify an image as cat or dog.

**Request**:

```bash
curl -X POST http://localhost:5001/api/classify \
  -F "image=@dog.jpg"
```

**Request Body**:

- Multipart form-data with `image` field (image file)

**Response** (200 OK):

```json
{
  "id": 42,
  "prediction": "dog",
  "confidence": 0.9974936,
  "dog_score": 0.9974936,
  "cat_score": 0.0025064,
  "success": true
}
```

**Error Response** (400/500):

```json
{
  "error": "No image provided",
  "success": false
}
```

### Endpoint: `GET /api/stats`

Get aggregated classification statistics.

**Request**:

```bash
curl http://localhost:5001/api/stats
```

**Response**:

```json
{
  "total_classifications": 42,
  "dog_count": 28,
  "cat_count": 14,
  "avg_confidence": 0.9875,
  "success": true
}
```

### Endpoint: `GET /health`

Health check endpoint.

**Response**:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

---

## 6. Testing & Quality Assurance

### Test Cases

1. **Functional**:
   - Valid image classification
   - Confidence bounds [0, 1]
   - Database persistence

2. **Edge Cases**:
   - Corrupted image file
   - Oversized image
   - Missing image in request
   - Database locked (concurrent writes)

3. **Performance**:
   - Inference time < 2s (CPU)
   - API response time < 2.5s
   - Database query time < 50ms

4. **Load**:
   - Sequential requests handling
   - Database write contention handling

---

## 7. File Structure

```
cat-dog-classifier/
├── run_local.py              # Flask backend
├── requirements.txt          # Python dependencies
├── models/
│   └── model.tflite         # TFLite model (224×224, 2 classes)
├── static/
│   └── index.html           # Frontend UI
├── assets/
│   └── images/
│       ├── dog.jpg
│       └── cat.jpg
├── results.db               # SQLite database (auto-created)
├── README.md                # Usage guide
└── DESIGN.md               # This file
```

---

## 8. Dependencies

See [requirements.txt](requirements.txt):

- Flask (web framework)
- OpenCV (image processing)
- Pillow (image I/O)
- NumPy (tensor operations)
- TensorFlow or ai-edge-litert (model inference)

---

## 9. Future Enhancements

For production deployment, scaling, and long-term development:

1. **GPU Acceleration**: Deploy on GPU-enabled cloud platform (Google Cloud Run, AWS SageMaker)
2. **Model Optimization**: Quantize to int8 for 3-4x faster inference
3. **Database**: Migrate to PostgreSQL for concurrent access
4. **Caching**: Add Redis for prediction caching
5. **Monitoring**: Add structured logging and error tracking
6. **Load Balancing**: Distribute across multiple inference servers
7. **Model Validation**: Test with large-scale datasets (ImageNet subset, custom datasets) to measure true accuracy metrics
8. **Confidence Thresholding**: Implement rejection class for images that are neither cats nor dogs or unable to determine due to noise (e.g., confidence < 0.7 → "Unknown")
9. **Enhanced Output**: Extend API response to include prediction class:
  ```json
  {
    "prediction": "unknown",
    "confidence": 0.65,
    "cat_score": 0.35,
    "dog_score": 0.30
  }
  ```

---

## 10. Conclusion

This classifier demonstrates a complete ML pipeline: from model inference to web service to persistent storage. The local CPU-based design allows easy development and testing, with clear paths for optimization and scaling when needed.
