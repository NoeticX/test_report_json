# CBC Lab Report OCR Backend

FastAPI backend that processes CBC lab report images using docTR OCR engine.

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the virtual environment:
- Windows: `venv\Scripts\activate`
- Linux/Mac: `source venv/bin/activate`

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Server

```bash
python main.py
```

Or with uvicorn directly:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at http://localhost:8000

## API Endpoints

### POST /ocr/extract
Upload an image file (PNG/JPG) to extract text using OCR.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: file (image file)

**Response:**
```json
{
  "filename": "cbc_report.jpg",
  "pages": [...],
  "full_text": "extracted text...",
  "cbc_data": {
    "hemoglobin": "14.5",
    "wbc": "7.2"
  }
}
```

### GET /
Health check endpoint.

## API Documentation

Once the server is running, visit:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
