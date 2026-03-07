"""
GLM Vision OCR - FastAPI Backend
RESTful API endpoint for CBC lab report OCR processing.
"""

import os
import sys
import tempfile
import base64
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Add parent directory to path to import OCR module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from glm_vision_ocr import (
    extract_test_report,
    list_available_models,
    HAS_PIL
)

# ============== Configuration ==============
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "gif", "bmp"}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
DEFAULT_MODEL = "glm-ocr"
# ===========================================

app = FastAPI(
    title="GLM Vision OCR API",
    description="Extract structured data from CBC lab reports and medical documents using OCR",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============== Response Models ==============
class PatientInfo(BaseModel):
    name: Optional[str] = ""
    age: Optional[str] = ""
    sex: Optional[str] = ""
    date: Optional[str] = ""


class LabInfo(BaseModel):
    name: Optional[str] = ""
    address: Optional[str] = ""


class TestResult(BaseModel):
    name: Optional[str] = ""
    value: Optional[str] = ""
    unit: Optional[str] = ""
    reference: Optional[str] = ""
    flag: Optional[str] = ""


class OCRResponse(BaseModel):
    success: bool
    message: str
    data: Optional[dict] = None


class HealthResponse(BaseModel):
    status: str
    ollama: bool
    models: list
    pil_available: bool


# ============== Helper Functions ==============
def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


async def save_upload_file(upload_file: UploadFile) -> str:
    """Save uploaded file to temp directory and return path."""
    # Create temp file with proper extension
    ext = upload_file.filename.rsplit('.', 1)[1].lower() if '.' in upload_file.filename else 'png'
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
    
    try:
        content = await upload_file.read()
        temp_file.write(content)
        temp_file.close()
        return temp_file.name
    except Exception as e:
        temp_file.close()
        os.unlink(temp_file.name)
        raise e


# ============== API Endpoints ==============
@app.get("/", tags=["Health"])
async def root():
    """API root - basic info."""
    return {
        "name": "GLM Vision OCR API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API and Ollama health status."""
    models = list_available_models()
    return {
        "status": "healthy" if models else "degraded",
        "ollama": len(models) > 0,
        "models": models,
        "pil_available": HAS_PIL
    }


@app.get("/models", tags=["Models"])
async def get_models():
    """Get list of available Ollama models."""
    models = list_available_models()
    return {"models": models, "default": DEFAULT_MODEL}


@app.post("/ocr", response_model=OCRResponse, tags=["OCR"])
async def process_ocr(
    image: UploadFile = File(..., description="CBC lab report image (PNG/JPG)"),
    model: str = Form(default=DEFAULT_MODEL, description="Ollama model to use"),
    preprocess: bool = Form(default=True, description="Apply image preprocessing")
):
    """
    Process a CBC lab report image and extract structured data as JSON.
    
    - **image**: Upload a PNG or JPG image of a CBC lab report
    - **model**: Ollama vision model (default: glm-ocr)
    - **preprocess**: Enable image enhancement (default: true)
    
    Returns JSON with patient info, lab info, and test results.
    """
    # Validate file type
    if not allowed_file(image.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    # Check file size
    content = await image.read()
    await image.seek(0)  # Reset for later read
    
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB"
        )
    
    # Save to temp file
    try:
        filepath = await save_upload_file(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    
    try:
        # Extract structured test report data
        result = extract_test_report(
            filepath,
            model=model,
            preprocess=preprocess,
            stream=False  # No streaming for API
        )
        return OCRResponse(
            success=True,
            message="CBC report extracted successfully",
            data=result
        )
    
    except ConnectionError as e:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running. Start it with: ollama serve"
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")
    finally:
        # Clean up temp file
        if os.path.exists(filepath):
            os.unlink(filepath)


@app.post("/ocr/base64", response_model=OCRResponse, tags=["OCR"])
async def process_ocr_base64(
    image_base64: str = Form(..., description="Base64 encoded image"),
    model: str = Form(default=DEFAULT_MODEL),
    preprocess: bool = Form(default=True)
):
    """
    Process a base64-encoded image and extract data.
    Alternative endpoint for clients that prefer base64 encoding.
    """
    try:
        # Decode base64
        image_data = base64.b64decode(image_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 encoding")
    
    # Save to temp file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    try:
        temp_file.write(image_data)
        temp_file.close()
        
        result = extract_test_report(
            temp_file.name,
            model=model,
            preprocess=preprocess,
            stream=False
        )
        return OCRResponse(
            success=True,
            message="CBC report extracted successfully",
            data=result
        )
    
    except ConnectionError:
        raise HTTPException(status_code=503, detail="Ollama is not running")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_file.name):
            os.unlink(temp_file.name)


# ============== Run Server ==============
if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "=" * 55)
    print("  GLM Vision OCR - FastAPI Server")
    print("=" * 55)
    print("\n📡 API running at:     http://localhost:8000")
    print("📚 Swagger docs at:    http://localhost:8000/docs")
    print("📘 ReDoc at:           http://localhost:8000/redoc")
    print("\nPress Ctrl+C to stop.\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, timeout_keep_alive=600)
