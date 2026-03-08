from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, ImageFilter
import io
import json
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
import logging
import re
import requests
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="CBC Lab Report OCR API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OCR model (loads once at startup)
logger.info("Loading docTR OCR model...")
ocr_model = ocr_predictor(pretrained=True)
logger.info("OCR model loaded successfully")

# Ollama configuration for Qwen 3.5 3B
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3.5:cloud"
logger.info(f"Configured to use Ollama with model: {OLLAMA_MODEL} at {OLLAMA_BASE_URL}")


def preprocess_image_for_ocr(image: Image.Image) -> bytes:
    """
    Preprocess image to improve OCR quality on scanned lab reports.
    """
    # Ensure RGB input
    img = image.convert("RGB")

    # Upscale small images for better character recognition
    min_width = 1800
    if img.width < min_width:
        scale = min_width / img.width
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    # Convert to grayscale + improve contrast + slight sharpen
    gray = ImageOps.grayscale(img)
    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    enhanced = enhanced.filter(ImageFilter.SHARPEN)

    # Back to RGB for docTR pipeline compatibility
    final_img = enhanced.convert("RGB")

    buffer = io.BytesIO()
    final_img.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


@app.get("/")
async def root():
    return {"message": "CBC Lab Report OCR API", "status": "running"}


@app.post("/ocr/extract")
async def extract_text_from_image(file: UploadFile = File(...), extraction_method: str = "llm"):
    """
    Extract text from CBC lab report image using docTR OCR.
    
    Args:
        file: Image file (PNG/JPG)
        extraction_method: Method to extract CBC data - 'llm' (default) or 'regex'
    
    Returns:
        JSON with extracted text and structured data
    """
    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Please upload an image (PNG/JPG)"
            )
        
        # Read the image file
        logger.info(f"Processing file: {file.filename}")
        image_data = await file.read()
        
        # Validate and preprocess image with PIL
        try:
            image = Image.open(io.BytesIO(image_data))
            logger.info(f"Image loaded: {image.format}, Size: {image.size}, Mode: {image.mode}")
            image_data = preprocess_image_for_ocr(image)
            image.close()
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid or corrupted image file: {str(e)}"
            )
        
        # Use docTR with bytes directly (as per official documentation)
        doc = DocumentFile.from_images(image_data)
        
        # Perform OCR
        logger.info("Running OCR...")
        ocr_start_time = time.time()
        result = ocr_model(doc)
        ocr_duration = time.time() - ocr_start_time
        
        # Extract text in structured format
        extracted_data = {
            "filename": file.filename,
            "pages": []
        }
        
        confidence_values = []

        # Parse the OCR result
        for page_idx, page in enumerate(result.pages):
            page_data = {
                "page_number": page_idx + 1,
                "blocks": []
            }
            
            for block in page.blocks:
                block_text = []
                for line in block.lines:
                    words = []
                    for word in line.words:
                        words.append(word.value)
                        if hasattr(word, "confidence") and word.confidence is not None:
                            confidence_values.append(float(word.confidence))

                    line_text = " ".join(words)
                    if line_text.strip():
                        block_text.append(line_text)
                
                if block_text:
                    page_data["blocks"].append({
                        "text": "\n".join(block_text)
                    })
            
            extracted_data["pages"].append(page_data)
        
        # Create a flattened full text view
        full_text = []
        for page in extracted_data["pages"]:
            for block in page["blocks"]:
                full_text.append(block["text"])
        
        # Set full text
        extracted_data["full_text"] = "\n\n".join(full_text)

        # OCR quality signal for frontend/debugging
        extracted_data["ocr_quality"] = {
            "avg_confidence": round(sum(confidence_values) / len(confidence_values), 4) if confidence_values else None,
            "word_count": len(confidence_values)
        }
        
        # Extract CBC data using selected method (llm or regex)
        cbc_start_time = time.time()
        if extraction_method.lower() == "regex":
            cbc_data = extract_cbc_from_text(extracted_data["full_text"])
            extracted_data["extraction_method"] = "regex"
        else:
            cbc_data = extract_cbc_with_qwen(extracted_data["full_text"])
            extracted_data["extraction_method"] = "llm"
        cbc_duration = time.time() - cbc_start_time
        
        extracted_data["cbc_data"] = cbc_data
        
        # Add timing information
        extracted_data["timing"] = {
            "ocr_duration": round(ocr_duration, 2),
            "cbc_extraction_duration": round(cbc_duration, 2),
            "total_duration": round(ocr_duration + cbc_duration, 2)
        }
        
        logger.info(f"OCR completed successfully in {ocr_duration:.2f}s, CBC extraction in {cbc_duration:.2f}s")
        return JSONResponse(content=extracted_data)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


def extract_cbc_with_qwen(text: str) -> dict:
    """
    Extract CBC parameters from text using Qwen 3.5 3B cloud model via Ollama for JSON extraction.
    
    Args:
        text: Full extracted text from OCR
    
    Returns:
        Dictionary with CBC parameters and values as JSON
    """
    try:
        # Create an intelligent prompt for Qwen to extract all CBC data
        prompt = f"""You are a medical data extraction expert. Analyze the following lab report text and intelligently extract ALL Complete Blood Count (CBC) test parameters and values present.

Lab Report Text:
{text}

For each test parameter found in the report, create a JSON object entry with:
- The standardized parameter name (use commonly understood medical abbreviations/names)
- value: the numeric value
- unit: the measurement unit
- reference_range: the normal reference range if provided, or null if not available

Return ONLY valid JSON with no markdown formatting, no explanations, no extra text. Extract all parameters intelligently - do not limit to a predefined list. Examples of CBC parameters you might find: hemoglobin, hematocrit, RBC count, WBC count, platelets, MCV, MCH, MCHC, neutrophils, lymphocytes, monocytes, eosinophils, basophils, MPV, RDW, etc.

Format:
{{
  "parameter_name": {{
    "value": "number",
    "unit": "unit_string",
    "reference_range": "range or null"
  }}
}}"""

        # Call Ollama API with JSON format mode for guaranteed valid JSON
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.3,
                "format": "json",
            },
            timeout=300
        )
        
        if response.status_code != 200:
            logger.error(f"Ollama API error: {response.status_code} - {response.text}")
            return {}
        
        # Extract response text
        response_data = response.json()
        response_text = response_data.get("response", "")
        
        logger.debug(f"Raw Ollama response: {response_text}")
        
        # Remove markdown code blocks if present
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0]
        
        # Extract JSON from response
        json_start = response_text.find("{")
        json_end = response_text.rfind("}") + 1
        
        if json_start != -1 and json_end > json_start:
            json_str = response_text[json_start:json_end]
            logger.debug(f"Extracted JSON string: {json_str}")
            
            try:
                cbc_data = json.loads(json_str)
                logger.info("CBC data extracted successfully using Qwen model via Ollama")
                return cbc_data
            except json.JSONDecodeError as e:
                logger.error(f"JSON parsing error: {str(e)}")
                logger.error(f"Failed to parse: {json_str}")
                return {}
        else:
            logger.warning("No JSON found in Qwen model output")
            logger.warning(f"Full response: {response_text}")
            return {}
            
    except requests.exceptions.ConnectionError:
        logger.error(f"Failed to connect to Ollama at {OLLAMA_BASE_URL}. Make sure Ollama is running.")
        return {}
    except Exception as e:
        logger.error(f"Error extracting CBC data with Qwen model: {str(e)}")
        return {}


def extract_cbc_from_text(text: str) -> dict:
    """
    Extract CBC parameters from plain text using regex patterns.
    Fallback method when Qwen extraction fails.
    
    Args:
        text: Full extracted text from OCR
    
    Returns:
        Dictionary with CBC parameters and values
    """
    cbc_data = {}

    # Normalize common OCR confusions for search only
    def normalize_line(s: str) -> str:
        s = s.lower().strip()
        s = s.replace("|", "l")
        s = s.replace("0", "o")
        s = re.sub(r"\s+", " ", s)
        return s

    def cleanup_value(v: str) -> str:
        v = v.strip().replace(",", "")
        v = v.replace("O", "0").replace("o", "0")
        v = re.sub(r"[^0-9.]", "", v)
        if v.count(".") > 1:
            first, *rest = v.split(".")
            v = first + "." + "".join(rest)
        return v

    param_aliases = {
        "haemoglobin": ["haemoglobin", "hemoglobin", "hb", "hgb"],
        "hematocrit": ["hematocrit", "hct", "pcv"],
        "rbc_count": ["rbc count", "rbc"],
        "total_leucocyte_count": ["total leucocyte count", "wbc", "tlc"],
        "platelet_count": ["platelet count", "platelets", "plt"],
        "mcv": ["mcv"],
        "mch": ["mch"],
        "mchc": ["mchc"],
        "neutrophils": ["neutrophils"],
        "lymphocytes": ["lymphocytes"],
        "monocytes": ["monocytes"],
        "eosinophils": ["eosinophils"],
        "basophils": ["basophils"],
        "mpv": ["mpv"],
        "rdw_cv": ["rdw-cv", "rdw cv"],
        "rdw_sd": ["rdw-sd", "rdw sd"],
    }

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    normalized_lines = [normalize_line(ln) for ln in lines]

    value_pattern = re.compile(r"\b\d+(?:\.\d+)?\b")
    range_pattern = re.compile(r"\b\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?\b")
    unit_pattern = re.compile(r"\b(g/dl|/cumm|f[l1]|pg|%|million/cumm|10\^3/ul|10\^6/ul)\b", re.IGNORECASE)

    for idx, nline in enumerate(normalized_lines):
        for param, aliases in param_aliases.items():
            if param in cbc_data:
                continue

            if not any(alias in nline for alias in aliases):
                continue

            # Collect candidate text window (same line + next few lines)
            window_lines = [lines[idx]]
            if idx + 1 < len(lines):
                window_lines.append(lines[idx + 1])
            if idx + 2 < len(lines):
                window_lines.append(lines[idx + 2])
            window_text = " ".join(window_lines)

            val_match = value_pattern.search(window_text)
            if not val_match:
                continue

            value = cleanup_value(val_match.group(0))
            ref_match = range_pattern.search(window_text)
            unit_match = unit_pattern.search(window_text)

            cbc_data[param] = {
                "value": value,
                "reference_range": ref_match.group(0).replace("–", "-") if ref_match else None,
                "unit": unit_match.group(0) if unit_match else None,
            }

    return cbc_data


def extract_cbc_from_tables(tables: list) -> dict:
    """
    Extract CBC parameters directly from structured table data.
    Uses CBC_MAP to match various parameter name aliases.
    
    Args:
        tables: List of extracted tables
    
    Returns:
        Dictionary with CBC parameters
    """
    cbc_data = {}
    
    # Comprehensive CBC parameter mapping with common aliases
    # This handles different naming conventions across labs
    CBC_MAP = {
        "haemoglobin": ["haemoglobin", "hemoglobin", "hb", "hgb", "hemo"],
        "hematocrit": ["hematocrit", "hct", "packed cell volume", "pcv"],
        "rbc_count": ["rbc count", "rbc", "red blood cell count", "rbcs"],
        "total_leucocyte_count": ["total leucocyte count", "tlc", "wbc", "white blood cell", "wcc"],
        "mcv": ["mcv", "mean corpuscular volume"],
        "mch": ["mch", "mean corpuscular hemoglobin"],
        "mchc": ["mchc", "mean corpuscular hemoglobin concentration"],
        "rdw": ["rdw", "rdw-cv", "rdw-sd", "red cell distribution width","RDW"],
        
        # Differential Leucocyte Count
        "neutrophils": ["neutrophils", "segmented neutrophils", "segs", "pmns"],
        "lymphocytes": ["lymphocytes", "lymphs"],
        "monocytes": ["monocytes", "monos"],
        "eosinophils": ["eosinophils", "eos"],
        "basophils": ["basophils", "basos"],
        
        # Absolute Leucocyte Count
        "absolute_neutrophils": ["absolute neutrophils", "absolute segs","abs. neutrophils"],
        "absolute_lymphocytes": ["absolute lymphocytes","abs. lymphocytes"],
        "absolute_monocytes": ["absolute monocytes","abs. monocytes"],
        "absolute_eosinophils": ["absolute eosinophils","abs. eosinophils"],
        "absolute_basophils": ["absolute basophils","abs. basophils"],
        # Platelet Indices
        "platelet_count": ["platelet count", "platelets", "plt", "thrombocytes"],
        "mpv": ["mpv", "mean platelet volume"],
        "pct": ["pct", "platelet crit"],
        "pdw": ["pdw", "platelet distribution width"],
    }
    
    # Process each table
    for table in tables:
        for row in table.get("rows", []):
            if len(row) >= 2:  # At minimum: parameter name and value
                param_name = row[0]["value"].lower().strip()
                value = row[1]["value"].strip() if len(row) > 1 else ""
                ref_range = row[2]["value"].strip() if len(row) > 2 else ""
                unit = row[3]["value"].strip() if len(row) > 3 else ""
                
                # Skip empty values
                if not param_name or not value:
                    continue
                
                # Match parameter name against all aliases
                matched = False
                for cbc_param, aliases in CBC_MAP.items():
                    for alias in aliases:
                        if alias.lower() in param_name:
                            cbc_data[cbc_param] = {
                                "value": value,
                                "reference_range": ref_range if ref_range else None,
                                "unit": unit if unit else None
                            }
                            matched = True
                            break
                    if matched:
                        break
    
    return cbc_data


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
