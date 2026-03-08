from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from paddleocr import PaddleOCR
import os
import shutil
import re
import requests
import json
import time


app = FastAPI()

# Enable CORS for the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize PaddleOCR with PP-OCRv5 (latest version)
# PP-OCRv5 offers improved accuracy and performance over v4
# use_doc_orientation_classify: Document orientation classification
# use_doc_unwarping: Document unwarping for curved/warped documents
# use_textline_orientation: Text line orientation classification
# lang='en': Use English models (supports 100+ languages)
ocr = PaddleOCR(
    use_doc_orientation_classify=False,  # Set to True if documents might be rotated
    use_doc_unwarping=False,             # Set to True for warped/curved documents
    use_textline_orientation=True,       # Set to True for text orientation correction
    lang='en'                             # Language code
)

# Ollama configuration for LLM-based extraction
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3.5:cloud"  # Qwen 3.5 3B - excellent at structured output and JSON generation

def query_ollama(prompt: str, timeout: int = 240) -> str:
    """Query Ollama API with a prompt and return the response."""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "temperature": 0.1,
        "options": {
            "num_ctx": 4096,
            "num_predict": 2048
        }
    }

    # Retry once with a higher timeout if first request times out
    timeouts = [timeout, max(timeout, 240)]
    try:
        print(f"Querying Ollama at {OLLAMA_BASE_URL} with model {OLLAMA_MODEL}...")
        for idx, t in enumerate(timeouts, start=1):
            try:
                response = requests.post(
                    f"{OLLAMA_BASE_URL}/api/generate",
                    json=payload,
                    timeout=(10, t)
                )
                print(f"Ollama response status: {response.status_code}")
                if response.status_code == 200:
                    result = response.json()
                    response_text = result.get("response", "").strip()
                    print(f"Ollama response length: {len(response_text)} chars")
                    return response_text
                print(f"Ollama error: {response.status_code} - {response.text}")
                return ""
            except requests.exceptions.ReadTimeout as e:
                print(f"Ollama read timeout on attempt {idx}/{len(timeouts)}: {e}")
                if idx == len(timeouts):
                    return ""
                print("Retrying Ollama with extended timeout...")
        return ""
    except requests.exceptions.ConnectionError as e:
        print(f"Ollama connection error: {e}")
        return ""  # Ollama not running
    except Exception as e:
        print(f"Ollama error: {type(e).__name__}: {e}")
        return ""

def extract_json_with_ollama(text_lines: list) -> dict:
    """Use Ollama to extract structured data from OCR text."""
    print("Starting Ollama extraction...")

    # Keep prompt compact to avoid slow responses/timeouts
    normalized = [re.sub(r"\s+", " ", x).strip() for x in text_lines if isinstance(x, str) and x.strip()]
    compact_lines = []
    for ln in normalized:
        # remove repeated separators/noise lines
        if re.fullmatch(r'[-_=]{3,}', ln):
            continue
        compact_lines.append(ln)
        if len(compact_lines) >= 160:
            break

    text = "\n".join(compact_lines)
    if len(text) > 8000:
        text = text[:8000]
    print(f"Sending {len(compact_lines)} lines to Ollama ({len(text)} chars)")
    
    prompt = f"""Extract ALL medical test data from this lab report OCR text.

CRITICAL: Find EVERY SINGLE test mentioned. 
HEADER IGNORANCE: NEVER use category headers (e.g., "COMPLETE BLOOD COUNT", "HAEMATOLOGY", "Biochemistry", "Test Name") as the test "name".

Extract:
1. Patient: name, age, sex
2. All tests: for each test, extract name, numeric value, unit, reference range (if present), and H/L flag (if present)


Lab Report:
{text}

Return ONLY this JSON format (no text before/after):
{{
  "patient": {{"name": "", "age": "", "sex": ""}},
  "tests": [
    {{"name": "Test Name", "value": "1.5", "unit": "g/dL", "reference": "0.8-2.0", "flag": ""}},
    {{"name": "Another Test", "value": "120", "unit": "mg/dL", "reference": "70-100", "flag": "H"}}
  ]
}}"""
    
    response = query_ollama(prompt)
    if not response:
        print("No response from Ollama")
        return None
    
    print(f"Got Ollama response: {response[:300]}...")

    def _cleanup_json_string(s: str) -> str:
        s = s.strip()
        # Fix common model formatting issues
        s = re.sub(r',\s*}', '}', s)       # trailing comma before }
        s = re.sub(r',\s*]', ']', s)       # trailing comma before ]
        # Normalize excessive whitespace while preserving quotes and structure
        # Remove newlines and extra spaces inside the JSON
        s = re.sub(r'\s+', ' ', s)
        s = re.sub(r'\s*:\s*', ': ', s)    # normalize spacing around colons
        s = re.sub(r'\s*,\s*', ', ', s)    # normalize spacing around commas
        s = re.sub(r'\[\s+', '[', s)       # remove space after [
        s = re.sub(r'\s+\]', ']', s)       # remove space before ]
        s = re.sub(r'\{\s+', '{', s)       # remove space after {
        s = re.sub(r'\s+\}', '}', s)       # remove space before }
        return s

    def _extract_balanced_json_object(s: str) -> str:
        start = s.find('{')
        if start == -1:
            return ""
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == '\\':
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
        return ""

    # Extract JSON from response
    try:
        # 1) Best case: response is already pure JSON
        cleaned = _cleanup_json_string(response)
        print(f"Cleaned JSON: {cleaned[:300]}...")
        parsed = json.loads(cleaned)
        print(f"Successfully parsed JSON from Ollama with {len(parsed.get('tests', []))} tests")
        return parsed
    except json.JSONDecodeError as e1:
        print(f"Direct parse failed: {e1}")
    except Exception as e1:
        print(f"Direct parse error: {type(e1).__name__}: {e1}")

    try:
        # 2) If wrapped in markdown block
        code_block = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', response, re.IGNORECASE)
        if code_block:
            candidate = _cleanup_json_string(code_block.group(1))
            parsed = json.loads(candidate)
            print(f"Successfully parsed JSON from code block with {len(parsed.get('tests', []))} tests")
            return parsed

        # 3) Balanced object extraction from mixed text
        candidate = _extract_balanced_json_object(response)
        if candidate:
            candidate = _cleanup_json_string(candidate)
            print(f"Extracted balanced JSON: {candidate[:300]}...")
            parsed = json.loads(candidate)
            print(f"Successfully parsed JSON from Ollama with {len(parsed.get('tests', []))} tests")
            return parsed

        print(f"No valid JSON structure found in Ollama response")
    except json.JSONDecodeError as e:
        print(f"Error parsing Ollama JSON: {e}")
        print(f"Cleaned response was: {candidate if 'candidate' in locals() else cleaned[:1000]}")
    except Exception as e:
        print(f"Unexpected error: {type(e).__name__}: {e}")
    
    return None


def _normalize_lines(lines):
    normalized = []
    for line in lines:
        if not isinstance(line, str):
            continue
        clean = re.sub(r"\s+", " ", line).strip()
        if clean:
            normalized.append(clean)
    return normalized


def _is_low_quality_text(lines):
    if not lines:
        return True
    single_char_count = sum(1 for x in lines if len(x.strip()) == 1)
    ratio = single_char_count / len(lines)
    return ratio >= 0.6


def _extract_lines_from_predict_result(result):
    """
    Extract text lines from PaddleOCR 3.x predict() output across possible formats.
    """
    extracted = []

    def add_text(value):
        if isinstance(value, str):
            # If text contains newlines, split into separate lines
            for part in value.splitlines():
                part = part.strip()
                if part:
                    extracted.append(part)
        elif isinstance(value, (list, tuple)):
            for item in value:
                add_text(item)

    def walk(item):
        if item is None:
            return

        # Strings
        if isinstance(item, str):
            add_text(item)
            return

        # Dict-like outputs
        if isinstance(item, dict):
            for key in ("ocr_text", "rec_texts", "text", "texts"):
                if key in item:
                    add_text(item[key])
            return

        # Sequence outputs
        if isinstance(item, (list, tuple)):
            for sub in item:
                walk(sub)
            return

        # Object outputs (PaddleOCR result objects)
        for attr in ("ocr_text", "rec_texts", "text", "texts"):
            if hasattr(item, attr):
                add_text(getattr(item, attr))

    walk(result)
    return _normalize_lines(extracted)


def _extract_lines_from_legacy_result(result):
    """
    Extract text lines from PaddleOCR legacy ocr() output format.
    """
    extracted = []
    if result and len(result) > 0:
        for page in result:
            if page:
                for line in page:
                    if line and len(line) >= 2:
                        text = line[1][0] if isinstance(line[1], tuple) else str(line[1])
                        if text and text.strip():
                            extracted.append(text.strip())
    return _normalize_lines(extracted)

def parse_paddle_to_json(text_lines):
    """
    Converts raw text lines from PaddleOCR into the structured CBC JSON.
    Flexible extraction - finds ANY test with a numeric value, not just predefined ones.
    """
    structured_data = {
        "patient": {"name": "", "age": "", "sex": ""},
        "tests": []
    }
    
    # Join all text for easier searching
    full_text = " ".join(text_lines)
    
    # 1. Extract Patient Info
    # Look for age patterns
    age_patterns = [
        r'(?:Age|age|AGE)[\s:]*(\d{1,3})\s*(?:Years?|Yrs?|Y\b)',
        r'(\d{1,3})\s*(?:Years?|Yrs?|Y\b)',
        r'Age[\s:]+(\d{1,3})'
    ]
    for pattern in age_patterns:
        age_match = re.search(pattern, full_text, re.IGNORECASE)
        if age_match:
            structured_data["patient"]["age"] = age_match.group(1)
            break
    
    # Look for sex/gender
    if re.search(r'\b(Male|M(?!\w)|Man)\b', full_text, re.IGNORECASE):
        structured_data["patient"]["sex"] = "Male"
    elif re.search(r'\b(Female|F(?!\w)|Woman)\b', full_text, re.IGNORECASE):
        structured_data["patient"]["sex"] = "Female"
    
    # Look for name patterns
    name_patterns = [
        r'(?:Name|Patient|Patient Name)[\s:]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
        r'(?:Mr|Mrs|Ms|Dr)[\s.]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)'
    ]
    for pattern in name_patterns:
        name_match = re.search(pattern, full_text)
        if name_match:
            structured_data["patient"]["name"] = name_match.group(1)
            break

    # 2. Extract Test Results - FLEXIBLE APPROACH
    # Look for lines that contain both text and numbers
    seen_tests = set()

    def _is_admin_line(line_text: str) -> bool:
        lower = line_text.lower().strip()
        admin_patterns = [
            r'^page\s*\d+\s*of\s*\d+',
            r'^sample\s*collection',
            r'^generated\s*on\s*[:\-]',
            r'^thanks\s*for\s*reference',
            r'^end\s*of\s*report',
            r'^instruments?\s*:',
            r'^interpretation\s*:',
            r'^medical\s*lab\s*technician',
            r'^dr\.?\s+[a-z]'
        ]
        if any(re.search(pattern, lower, re.IGNORECASE) for pattern in admin_patterns):
            return True

        admin_keywords = [
            'sample collection', 'page', 'generated on', 'medical lab technician',
            'pathologist', 'thanks for reference', 'end of report', 'drlogy',
            'www.', '.com', 'phone', 'email', 'address'
        ]
        return any(keyword in lower for keyword in admin_keywords)
    
    for i, line in enumerate(text_lines):
        line = line.strip()
        
        # Skip empty or very short lines
        if len(line) < 3:
            continue
        
        # Skip header lines (lines in first 5 lines or all caps)
        if i < 5 or line.isupper():
            continue
        
        # Skip administrative/metadata lines
        skip_keywords = [
            'invoice', 'delivery', 'report no', 'date', 'printed', 'signature',
            'lab name', 'hospital', 'address', 'phone', 'email', 'sample',
            'collected', 'received', 'barcode', 'ref no', 'bill', 'receipt'
        ]
        if any(keyword in line.lower() for keyword in skip_keywords):
            continue

        if _is_admin_line(line):
            continue
        
        # Skip reference range lines (contain "Male:" or "Female:" with ranges)
        if re.search(r'(Male|Female|M/F)\s*:', line, re.IGNORECASE):
            continue
        
        # Skip date patterns (DD/MM/YY, MM/DD/YY, etc.)
        if re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', line):
            continue
        
        # Skip lines that are mostly reference ranges (contain "-" between numbers)
        if re.search(r'\d+\.?\d*\s*-\s*\d+\.?\d*', line):
            continue
        
        # Check if line contains numbers - potential test line
        if not re.search(r'\d', line):
            continue
        
        # Split line into words
        parts = line.split()
        
        # Try to identify test name and value
        test_name_parts = []
        value = ""
        unit = ""
        flag = ""
        
        for part in parts:
            # Numeric value (with optional unit suffix)
            if re.match(r'^[\d.]+[A-Za-z%]*$', part):
                # Extract just the numeric part
                num_match = re.match(r'([\d.]+)(.*)', part)
                if num_match:
                    value = num_match.group(1)
                    unit = num_match.group(2)
            # Flag indicator (H, L, >, <, etc)
            elif re.match(r'^[<>HL*]+$', part, re.IGNORECASE):
                if 'H' in part.upper() or '>' in part:
                    flag = "H"
                elif 'L' in part.upper() or '<' in part:
                    flag = "L"
            # Everything else is part of test name
            else:
                test_name_parts.append(part)
        
        test_name = ' '.join(test_name_parts).strip()
        
        # If we have a value but no test name, try the previous line
        if value and not test_name and i > 0:
            test_name = text_lines[i-1].strip()
        
        # If still no value found, check next line
        if not value and i + 1 < len(text_lines):
            next_line = text_lines[i + 1]
            value_match = re.search(r'([\d.]+)([A-Za-z%/]*)', next_line)
            if value_match:
                value = value_match.group(1)
                unit = value_match.group(2)
                # If test name wasn't found, use current line
                if not test_name:
                    test_name = line
        
        # Add test if we have both name and value
        if test_name and value:
            # Clean up test name (remove extra whitespace)
            test_name = re.sub(r'\s+', ' ', test_name).strip()

            # Skip administrative labels and page/footer noise
            if _is_admin_line(test_name):
                continue
            
            # Skip if test name is just a unit (g/dL, mg/dL, etc.)
            if re.match(r'^[\w/]+(/[\w]+)?$', test_name) and len(test_name) < 8:
                continue
            
            # Skip if test name has suspicious patterns
            if any(x in test_name.lower() for x in [':', 'date', 'no.', 'no :']):
                continue
            
            # Require test name to have at least one letter sequence of 3+ chars
            if not re.search(r'[A-Za-z]{3,}', test_name):
                continue
            
            # Avoid duplicates
            test_key = test_name.lower()
            if test_key not in seen_tests:
                seen_tests.add(test_key)
                structured_data["tests"].append({
                    "name": test_name,
                    "value": value,
                    "unit": unit,
                    "reference": "",
                    "flag": flag
                })

    return structured_data


@app.post("/api/extract-cbc")
async def extract_cbc_endpoint(file: UploadFile = File(...), prompt: str = Form(default=""), use_llm: bool = Form(default=False)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (PNG/JPG)")

    temp_file_path = f"temp_{file.filename}"
    
    # Start timing
    start_time = time.time()
    ocr_time = 0
    extraction_time = 0
    
    try:
        # Save image temporarily
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Time OCR operation
        ocr_start = time.time()
        # Run PaddleOCR 3.x - predict() returns list of result objects
        result = ocr.predict(temp_file_path)
        ocr_time = time.time() - ocr_start
        extracted_lines = _extract_lines_from_predict_result(result)

        # If low quality, try legacy format
        if _is_low_quality_text(extracted_lines):
            legacy_ocr_start = time.time()
            legacy_result = ocr.ocr(temp_file_path, cls=True)
            ocr_time += time.time() - legacy_ocr_start
            legacy_lines = _extract_lines_from_legacy_result(legacy_result)

            if len(legacy_lines) > len(extracted_lines) or not _is_low_quality_text(legacy_lines):
                extracted_lines = legacy_lines
        
        # Time extraction operation
        extraction_start = time.time()
        # Extract using selected method
        if use_llm:
            # User explicitly requested Ollama - use only Ollama, no fallback
            json_result = extract_json_with_ollama(extracted_lines)
            extraction_time = time.time() - extraction_start
            if not json_result:
                raise HTTPException(status_code=500, detail="Ollama extraction failed. Check if Ollama is running and has the 'phi' model loaded.")
            total_time = time.time() - start_time
            return {
                "raw_lines": extracted_lines,
                "structured_data": json_result,
                "extraction_method": "ollama",
                "timing": {
                    "ocr_time": round(ocr_time, 2),
                    "extraction_time": round(extraction_time, 2),
                    "total_time": round(total_time, 2)
                }
            }
        else:
            # Use regex-based extraction (default)
            json_result = parse_paddle_to_json(extracted_lines)
            extraction_time = time.time() - extraction_start
            total_time = time.time() - start_time
            return {
                "raw_lines": extracted_lines,
                "structured_data": json_result,
                "extraction_method": "regex",
                "timing": {
                    "ocr_time": round(ocr_time, 2),
                    "extraction_time": round(extraction_time, 2),
                    "total_time": round(total_time, 2)
                }
            }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)