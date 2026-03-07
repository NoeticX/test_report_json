# GLM Vision OCR

Extract structured data from CBC lab reports using OCR powered by Ollama and GLM-OCR.

## Project Structure

```
glm_ocr_test/
├── api/
│   ├── main.py              # FastAPI backend
│   └── requirements.txt     # Python dependencies
├── frontend/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── App.js           # React main component
│   │   ├── App.css          # Styles
│   │   └── index.js         # Entry point
│   └── package.json
├── glm_vision_ocr.py        # Core OCR functions
└── README.md
```

## Prerequisites

1. **Ollama** installed and running with `glm-ocr` model:
   ```bash
   ollama serve
   ollama pull glm-ocr
   ```

2. **Python 3.9+** with pip

3. **Node.js 18+** with npm (for React frontend)

## Quick Start

### 1. Start the FastAPI Backend

```bash
cd C:\Users\Public\glm_ocr_test\api

# Install dependencies
pip install -r requirements.txt

# Run server
python main.py
```

API will be available at:
- **API**: http://localhost:8000
- **Swagger Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### 2. Start the React Frontend

```bash
cd C:\Users\Public\glm_ocr_test\frontend

# Install dependencies
npm install

# Start development server
npm start
```

Frontend will open at http://localhost:3000

## API Endpoints

### `POST /ocr`
Upload an image for OCR processing.

**Request (multipart/form-data):**
- `image`: Image file (PNG, JPG)
- `mode`: `report` (structured) or `text` (raw OCR)
- `preprocess`: `true` or `false`
- `model`: Ollama model name (default: `glm-ocr`)

**Response:**
```json
{
  "success": true,
  "message": "CBC report extracted successfully",
  "data": {
    "patient": {
      "name": "John Doe",
      "age": "45",
      "sex": "Male",
      "date": "2024-01-15"
    },
    "lab": {
      "name": "City Diagnostics",
      "address": "123 Medical Lane"
    },
    "tests": [
      {
        "name": "Hemoglobin",
        "value": "14.5",
        "unit": "g/dL",
        "reference": "13.5-17.5",
        "flag": ""
      }
    ]
  }
}
```

### `GET /health`
Check API and Ollama status.

### `GET /models`
List available Ollama models.

## Usage Example (cURL)

```bash
curl -X POST "http://localhost:8000/ocr" \
  -F "image=@cbc_report.png" \
  -F "mode=report" \
  -F "preprocess=true"
```

## Configuration

Edit `api/main.py` to change:
- `DEFAULT_MODEL` - Default Ollama model
- `MAX_FILE_SIZE` - Maximum upload size (default: 16MB)
- `ALLOWED_EXTENSIONS` - Allowed image formats

Edit `glm_vision_ocr.py` to change:
- `MAX_DIM` - Image resize dimension (default: 768)
- `num_ctx` - Context window size (default: 8192)

## Troubleshooting

**"Cannot connect to API server"**
- Make sure FastAPI is running: `python api/main.py`
- Check port 8000 is not blocked

**"Ollama is not running"**
- Start Ollama: `ollama serve`
- Pull model: `ollama pull glm-ocr`

**Slow processing**
- OCR runs on CPU, expect 30-60 seconds per image
- Reduce image size or `MAX_DIM` for faster processing
