

# 📸 CBC Lab Report OCR Extractor

Extract structured data from CBC (Complete Blood Count) lab report images using:

**PaddleOCR + FastAPI + React (+ Optional Ollama LLM)**

---

## ✨ Features

* 📤 Upload CBC lab report images (PNG/JPG)
* 🔍 Extract text using PaddleOCR
* 📊 Parse patient info & test results
* 🧠 Optional LLM-based intelligent parsing (Ollama)
* 📋 View structured JSON output
* 🔐 100% Local Processing (Privacy Friendly)

---

# 🚀 Tech Stack

## Backend

* Python 3.8+
* FastAPI
* PaddleOCR
* Pillow
* Ollama (optional – LLM parsing)

## Frontend

* React 18
* Axios
* CSS3

---

# 📂 Project Structure

```
paddleocr/
│
├── main.py               # FastAPI backend
├── requirements.txt      # Python dependencies
│
├── frontend/             # React frontend
│   ├── src/
│   ├── package.json
│
├── setup.bat             # Windows setup
├── setup.sh              # Linux/Mac setup
└── README.md
```

---

# ⚙️ Installation

## 🔹 Prerequisites

* Python 3.8+
* Node.js 14+
* Internet (first-time model download)

Check versions:

```bash
python --version
node --version
npm --version
```

---


### Clone, switch branch, create a venv

```bash
git clone https://github.com/NoeticX/test_report_json.git
git checkout lighton-ocr
cd test_report_json/backend
conda create -n lighton python=3.13 -y
conda activate lighton
pip install -r requirements.txt
```


---

# 🧠 Optional: Install Ollama (LLM Mode)

Ollama enables intelligent LLM-based parsing instead of regex.

### Install

Download from:

👉 [https://ollama.ai](https://ollama.ai)

Or via terminal:

**Mac**

```bash
brew install ollama
```

**Linux**

```bash
curl https://ollama.ai/install.sh | sh
```

**Windows**
Download installer from the website.

---

### Pull a Model

```bash
ollama pull qwen3.5:cloud
# or
ollama pull qwen2.5:3b
```

---

# ▶️ Run the Application

## 1️⃣ (Optional) Start Ollama

```bash
ollama serve
```

Runs at:

```
http://localhost:11434
```

---

## 2️⃣ Start Backend

```bash
python main.py
```

Backend:

```
http://localhost:8000
```

Swagger API Docs:

```
http://localhost:8000/docs
```

---

## 3️⃣ Start Frontend (New Terminal)

```bash
cd test_report_json/frontend
npm install
npm start
```

Frontend:

```
http://localhost:3000
```

---

# 📖 How to Use

1. Open `http://localhost:3000`
2. Upload a CBC lab report image (PNG/JPG)
3. Click **Extract Data**
4. View:

   * Patient Information
   * Test Results
   * Raw JSON

⏱ Processing time:

* Regex mode: **2–5 seconds**
* LLM mode (CPU): **10–30 seconds**
* LLM mode (GPU): **3–8 seconds**

---

# 🔌 API Endpoint

## `POST /api/extract-cbc`

### Example (cURL)

```bash
curl -X POST "http://localhost:8000/api/extract-cbc" \
  -F "file=@lab_report.jpg"
```

### Example Response

```json
{
  "structured_data": {
    "patient": {
      "age": "45",
      "sex": "Male"
    },
    "tests": [
      {
        "name": "Hemoglobin",
        "value": "14.5",
        "unit": "g/dL"
      }
    ]
  }
}
```

---

# 🧠 Parsing Modes

## 1️⃣ Standard Mode (Regex-Based)

* Fast
* Lightweight
* CPU friendly
* Requires predefined test names

Good for structured lab formats.

---

## 2️⃣ Advanced Mode (Ollama LLM)

* Context-aware understanding
* Handles varied report layouts
* More accurate extraction
* Fully local (no cloud API)

Enable in `main.py`:

```python
USE_OLLAMA = True
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434"
```

Switch logic:

```python
if USE_OLLAMA:
    result = parse_with_ollama(raw_text)
else:
    result = parse_with_regex(raw_text)
```

---

# 🤖 Recommended Ollama Models

| Model       | Speed  | Accuracy              | CPU Friendly      |
| ----------- | ------ | --------------------- | ----------------- |
| mistral     | Fast   | Good                  | ✅                 |
| neural-chat | Fast   | Good                  | ✅                 |
| qwen2.5:3b  | Medium | Excellent JSON output | ✅                 |
| llama2      | Medium | Very Good             | ⚠ GPU Recommended |

---

# 🛠 Extend the Project

### Add More CBC Tests (Regex Mode)

Edit inside `main.py`:

```python
common_tests = [
    "Hemoglobin", "WBC", "RBC",
    "Platelet", "MCV", "MCH", "MCHC"
]
```

---

# 🐛 Common Issues

### Port Already in Use

Change port in:

```python
uvicorn.run(app, port=9000)
```

---

### First Run Is Slow

Normal. PaddleOCR downloads models (~150MB).

---

### Ollama Not Connecting

```bash
curl http://localhost:11434
```

If not running:

```bash
ollama serve
```

Or disable:

```python
USE_OLLAMA = False
```

---

# 🔐 Privacy & Security

* ✔ 100% Local Processing
* ✔ No Cloud API Calls
* ✔ Images Not Stored
* ✔ Temporary Files Auto-Deleted

Medical data never leaves your machine.

---

# 📦 Production Ideas

* JWT Authentication
* Database integration (PostgreSQL/MongoDB)
* Docker deployment
* HTTPS + reverse proxy
* Rate limiting
* GPU acceleration for Ollama
* Model quantization

---

# 📄 License

For educational and medical data extraction purposes.

---




