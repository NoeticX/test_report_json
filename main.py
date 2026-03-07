import os
import re
import json
import base64
import tempfile
import requests
from pathlib import Path

"""
GLM Vision OCR via Ollama (Local, No API Key Required)
Extract information from test reports, prescriptions, and documents
using GLM-OCR or other vision models locally via Ollama.
"""

try:
    from PIL import Image, ImageEnhance, ImageFilter
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# ============== Helper Functions ==============
def encode_image_to_base64(image_path: str) -> str:
    """Encode image file to base64 string."""
    with open(image_path, 'rb') as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def preprocess_image(image_path: str, enhance: bool = True) -> str:
    """
    Preprocess image for better OCR quality.
    Returns path to processed image.
    """
    if not HAS_PIL:
        return image_path
    
    try:
        img = Image.open(image_path)
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        if enhance:
            # Enhance contrast
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.5)
            
            # Enhance brightness
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(1.1)
            
            # Sharpen
            img = img.filter(ImageFilter.SHARPEN)
        
        # Save to temp file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
        img.save(temp_file.name, 'PNG')
        temp_file.close()
        
        return temp_file.name
    except Exception as e:
        print(f"Warning: Image preprocessing failed: {e}")
        return image_path


def list_available_models(ollama_url: str = "http://localhost:11434") -> list:
    """List available Ollama models."""
    try:
        response = requests.get(f"{ollama_url}/api/tags", timeout=10)
        response.raise_for_status()
        models = response.json().get("models", [])
        return [m["name"] for m in models]
    except:
        return []


def process_folder(folder_path: str, model: str = "glm-ocr") -> dict:
    """
    Process all images in a folder.
    
    Args:
        folder_path: Path to folder containing images
        model: Ollama model to use
    
    Returns:
        Dictionary mapping filename to recognized text
    """
    results = {}
    image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    
    folder = Path(folder_path)
    for file_path in folder.iterdir():
        if file_path.suffix.lower() in image_extensions:
            print(f"Processing: {file_path.name}")
            try:
                text = recognize_handwriting(str(file_path), model=model)
                results[file_path.name] = text
                preview = text[:100] + "..." if len(text) > 100 else text
                print(f"  ✓ Recognized: {preview}")
            except Exception as e:
                results[file_path.name] = f"Error: {str(e)}"
                print(f"  ✗ Error: {e}")
    
    return results


def extract_test_report(
    image_path: str,
    model: str = "glm-ocr",
    ollama_url: str = "http://localhost:11434",
    preprocess: bool = True,
    report_type: str = "auto",
    stream: bool = True,
) -> dict:
    """
    Extract structured information from a medical/lab test report image.

    Args:
        image_path: Path to the test report image
        model: Ollama model to use (default: 'glm-ocr')
        ollama_url: Ollama API URL
        preprocess: Whether to preprocess image for better quality
        report_type: Type of report - 'blood', 'urine', 'thyroid', 'auto'
        stream: Whether to stream output (default: True)

    Returns:
        Dictionary with extracted test report data
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Step 1: Preprocess image for better OCR quality
    processed_path = image_path
    if preprocess and HAS_PIL:
        print("  Preprocessing image for better quality...")
        processed_path = preprocess_image(image_path, enhance=True)

    base64_image = encode_image_to_base64(processed_path)

    # --- PASS 1: Extract raw text from the image (no JSON, no examples) ---
    print("  Pass 1: Reading text from image...")
    text_payload = {
        "model": model,
        "prompt": (
            "Read all text in this medical report image. Output every line exactly as shown."
        ),
        "images": [base64_image],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 2048,
            "num_ctx": 4096,
        },
    }

    try:
        response = requests.post(
            f"{ollama_url}/api/generate", json=text_payload, timeout=(30, 600)
        )
        response.raise_for_status()
        raw_ocr_text = response.json().get("response", "")
        print(f"  Raw OCR text ({len(raw_ocr_text)} chars):")
        print(raw_ocr_text[:500])
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Cannot connect to Ollama at {ollama_url}. "
            "Make sure Ollama is running: ollama serve"
        )
    except requests.exceptions.HTTPError as e:
        if response.status_code == 404:
            raise ValueError(f"Model '{model}' not found. Install it with: ollama pull {model}")
        raise e

    # --- PASS 2: Parse raw OCR text into structured JSON using regex (instant, no model needed) ---
    print("\n  Pass 2: Parsing text into structured data...")
    structured_data = parse_cbc_text(raw_ocr_text)

    # Post-process to clean up common OCR errors
    structured_data = clean_ocr_output(structured_data)

    return {
        "structured_data": structured_data,
        "raw_text": raw_ocr_text,
        "model_used": model,
        "preprocessed": preprocess and HAS_PIL,
    }


def parse_cbc_text(raw_text: str) -> dict:
    """
    Parse raw OCR text from a CBC report into structured JSON.
    Uses regex patterns to extract patient info and test results.
    This is instant (no model call) and very reliable.
    """
    result = {"patient": {}, "tests": []}
    lines = raw_text.strip().split("\n")

    # --- Extract patient info ---
    for line in lines:
        line_lower = line.lower().strip()
        # Name (match: Name, Patient Name, Pat. Name, etc.)
        if "name" in line_lower and "test" not in line_lower:
            match = re.search(r'(?:patient\s*)?name\s*[:\-]?\s*[:\-]\s*(.+)', line, re.IGNORECASE)
            if not match:
                match = re.search(r'name\s*[:\-]\s*(.+)', line, re.IGNORECASE)
            if match:
                name = match.group(1).strip().rstrip(',').strip()
                if len(name) > 1 and len(name) < 80:
                    result["patient"]["name"] = name
        # Age / Gender / Sex (flexible matching)
        if "age" in line_lower or "gender" in line_lower or "sex" in line_lower:
            # Combined: Age/Gender: 25 Years / Male
            match = re.search(r'age[/\s]*(?:gender|sex)\s*[:\-]\s*(.+)', line, re.IGNORECASE)
            if match:
                parts = match.group(1).strip()
                age_match = re.search(r'(\d+)', parts)
                if age_match:
                    result["patient"]["age"] = age_match.group(1)
                if "female" in parts.lower():
                    result["patient"]["sex"] = "Female"
                elif "male" in parts.lower():
                    result["patient"]["sex"] = "Male"
            else:
                # Separate age line
                age_match = re.search(r'age\s*[:\-]\s*(\d+)', line, re.IGNORECASE)
                if age_match:
                    result["patient"]["age"] = age_match.group(1)
                # Separate sex/gender line
                sex_match = re.search(r'(?:sex|gender)\s*[:\-]\s*(\w+)', line, re.IGNORECASE)
                if sex_match and "sex" not in result.get("patient", {}):
                    val = sex_match.group(1).strip()
                    if val.lower() in ("male", "female", "m", "f"):
                        result["patient"]["sex"] = "Female" if val.lower() in ("female", "f") else "Male"
        # Date
        if "date" in line_lower:
            match = re.search(r'(?:report|sample|collection)?\s*date\s*[:\-]\s*(.+)', line, re.IGNORECASE)
            if match:
                date_val = match.group(1).strip().rstrip(',')
                if len(date_val) > 4 and "date" not in result.get("patient", {}):
                    result["patient"]["date"] = date_val
        # ID / UHID / Reg No
        if any(kw in line_lower for kw in ["uhid", "patient id", "reg no", "registration", "lab no"]):
            match = re.search(r'(?:uhid|patient\s*id|reg\.?\s*no|registration|lab\s*no)\.?\s*[:\-]\s*(.+)', line, re.IGNORECASE)
            if match:
                result["patient"]["id"] = match.group(1).strip()

    # --- Extract test results ---
    # Handles many common report layouts:
    #   TestName   Value   RefLow - RefHigh   Unit
    #   TestName   Value   Unit   RefLow - RefHigh
    #   TestName   Value   Unit   (no reference)
    #   TestName : Value Unit
    for line in lines:
        line = line.strip()
        if not line or len(line) < 3:
            continue

        # Skip headers and non-test lines
        skip_patterns = [
            r'^(test\s*description|test\s*name|investigation|result|ref\b|unit|parameter|observed|normal|biological)',
            r'^(name|age|gender|sex|patient|phone|report|collection|referred|hello|http|www|email|address)',
            r'^(haematology|complete blood|cbc|biochemistry|urine|department|section|sample|specimen|lab)',
            r'^(interpretation|instrument|thanks|signature|dr\.|medical|verified|approved|printed|page|end)',
            r'^(checked|authorised|remark|note|method|technology|disclaimer|this report)',
            r'^[-=*_#|]{3,}',
            r'^\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}',   # Date-only lines
            r'^\s*$',
        ]
        if any(re.match(p, line, re.IGNORECASE) for p in skip_patterns):
            continue

        # Remove leading serial numbers like "1." or "1)"
        cleaned_line = re.sub(r'^\d+[.)\s]+', '', line).strip()
        if not cleaned_line:
            continue

        # Remove flag indicators (H, L, High, Low) at end or within
        flag = ""
        flag_match = re.search(r'\b(HIGH|LOW|H|L|\*H|\*L|\*|ABNORMAL)\b\s*$', cleaned_line, re.IGNORECASE)
        if flag_match:
            flag_text = flag_match.group(1).upper().replace('*', '')
            if flag_text in ('H', 'HIGH'):
                flag = 'High'
            elif flag_text in ('L', 'LOW'):
                flag = 'Low'
            elif flag_text == 'ABNORMAL':
                flag = 'Abnormal'
            cleaned_line = cleaned_line[:flag_match.start()].strip()

        # Replace multiple spaces/tabs with a single separator
        parts_line = re.sub(r'[\t]+', '  ', cleaned_line)

        # ---- Pattern 1: TestName  Value  Low - High  Unit ----
        match = re.match(
            r'^([A-Za-z][A-Za-z\s\(\)./,\-]+?)\s{2,}'   # Test name (letters, spaced by 2+)
            r'([\d.,]+)\s+'                               # Value
            r'([\d.,]+\s*[-–—]\s*[\d.,]+)\s*'            # Ref range (e.g. "13 - 17" or "4.5-11")
            r'([a-zA-Z/%µμ^][a-zA-Z/%µμ.\d^/]*)?'        # Unit (optional)
            r'\s*$',
            parts_line
        )
        if match:
            result["tests"].append({
                "name": match.group(1).strip(),
                "value": match.group(2).strip(),
                "unit": (match.group(4) or "").strip(),
                "reference": match.group(3).strip(),
                "flag": flag
            })
            continue

        # ---- Pattern 2: TestName  Value  Unit  Low - High ----
        match = re.match(
            r'^([A-Za-z][A-Za-z\s\(\)./,\-]+?)\s{2,}'
            r'([\d.,]+)\s+'
            r'([a-zA-Z/%µμ^][a-zA-Z/%µμ.\d^/]*)\s+'
            r'([\d.,]+\s*[-–—]\s*[\d.,]+)'
            r'\s*$',
            parts_line
        )
        if match:
            result["tests"].append({
                "name": match.group(1).strip(),
                "value": match.group(2).strip(),
                "unit": match.group(3).strip(),
                "reference": match.group(4).strip(),
                "flag": flag
            })
            continue

        # ---- Pattern 3: TestName  Value  Low-High  Unit (no spaces in range) ----
        match = re.match(
            r'^([A-Za-z][A-Za-z\s\(\)./,\-]+?)\s+'
            r'([\d.,]+)\s+'
            r'([\d.,]+)\s*[-–—]\s*([\d.,]+)\s+'
            r'([a-zA-Z/%µμ^][a-zA-Z/%µμ.\d^/]*)\s*$',
            parts_line
        )
        if match:
            result["tests"].append({
                "name": match.group(1).strip(),
                "value": match.group(2).strip(),
                "unit": match.group(5).strip(),
                "reference": f"{match.group(3).strip()} - {match.group(4).strip()}",
                "flag": flag
            })
            continue

        # ---- Pattern 4: TestName : Value Unit (colon-separated) ----
        match = re.match(
            r'^([A-Za-z][A-Za-z\s\(\)./,\-]+?)\s*:\s*'
            r'([\d.,]+)\s*'
            r'([a-zA-Z/%µμ^][a-zA-Z/%µμ.\d^/]*)?\s*$',
            parts_line
        )
        if match:
            name = match.group(1).strip()
            if len(name) > 2:
                result["tests"].append({
                    "name": name,
                    "value": match.group(2).strip(),
                    "unit": (match.group(3) or "").strip(),
                    "reference": "",
                    "flag": flag
                })
                continue

        # ---- Pattern 5: TestName  Value  Unit (no reference) ----
        match = re.match(
            r'^([A-Za-z][A-Za-z\s\(\)./,\-]+?)\s{2,}'
            r'([\d.,]+)\s*'
            r'([a-zA-Z/%µμ^][a-zA-Z/%µμ.\d^/]*)?\s*$',
            parts_line
        )
        if match:
            name = match.group(1).strip()
            if len(name) > 2 and not name[0].isdigit():
                result["tests"].append({
                    "name": name,
                    "value": match.group(2).strip(),
                    "unit": (match.group(3) or "").strip(),
                    "reference": "",
                    "flag": flag
                })
                continue

        # ---- Pattern 6: TestName  Value (just name and number, 1+ space) ----
        match = re.match(
            r'^([A-Za-z][A-Za-z\s\(\)./,\-]{2,})\s+'
            r'([\d.,]+)\s*$',
            parts_line
        )
        if match:
            name = match.group(1).strip()
            if len(name) > 2:
                result["tests"].append({
                    "name": name,
                    "value": match.group(2).strip(),
                    "unit": "",
                    "reference": "",
                    "flag": flag
                })

    print(f"  Parsed {len(result['tests'])} tests from text")
    return result


def clean_ocr_output(data: dict) -> dict:
    """
    Clean up common OCR errors and hallucinations from the model output.
    """
    if not data:
        return data

    # Clean up tests array
    tests = data.get("tests", [])
    if tests:
        cleaned_tests = []
        seen_names = set()
        
        for test in tests:
            if not isinstance(test, dict):
                continue
                
            name = test.get("name", "").strip()
            value = str(test.get("value", "")).strip()
            
            # Skip completely empty entries
            if not name and not value:
                continue
            
            # Skip only very obvious non-test entries
            skip_exact = ["thanks for reference", "end of report", "---", "***"]
            if name.lower() in skip_exact:
                continue
            
            # Skip if name looks like a doctor signature line
            if name.lower().startswith("dr.") and "patholog" in name.lower():
                continue
            
            # Skip exact duplicate names
            name_key = name.lower().replace(" ", "").replace(".", "")
            if name_key in seen_names and len(name_key) > 3:
                continue
            seen_names.add(name_key)
            
            # Get reference
            reference = str(test.get("reference", "")).strip()
            
            cleaned_tests.append({
                "name": name,
                "value": value if value else "-",
                "unit": str(test.get("unit", "")).strip(),
                "reference": reference,
                "flag": str(test.get("flag", "")).strip()
            })
        
        data["tests"] = cleaned_tests[:50]  # Allow up to 50 tests
    
    return data


def print_test_report(result: dict):
    """Pretty-print extracted test report data."""
    print("\n" + "=" * 60)
    print("         EXTRACTED TEST REPORT DATA")
    print("=" * 60)

    data = result.get("structured_data", {})

    # Helper function to safely convert values to strings
    def safe_str(val):
        if val is None:
            return ""
        if isinstance(val, list):
            return ", ".join(str(v) for v in val) if val else ""
        return str(val)

    # Patient Info
    patient = data.get("patient_info", data.get("patient", {}))
    if patient:
        print("\n📋 PATIENT INFORMATION:")
        for key, val in patient.items():
            if val:
                print(f"   {key.replace('_', ' ').title():.<20} {safe_str(val)}")

    # Lab Info
    lab = data.get("lab_info", data.get("lab", {}))
    if lab:
        print("\n🏥 LABORATORY:")
        for key, val in lab.items():
            if val:
                print(f"   {key.replace('_', ' ').title():.<20} {safe_str(val)}")

    # Test Results
    tests = data.get("tests", [])
    if tests:
        print("\n🔬 TEST RESULTS:")
        print(f"   {'Test Name':<30} {'Value':<12} {'Unit':<12} {'Range':<20} Flag")
        print("   " + "-" * 80)
        for test in tests:
            name = safe_str(test.get('test_name', test.get('name', '')))
            value = safe_str(test.get('value', ''))
            unit = safe_str(test.get('unit', ''))
            ref_range = safe_str(test.get('reference_range', test.get('reference', test.get('range', ''))))
            flag = safe_str(test.get('flag', ''))
            
            # Skip empty rows
            if not name and not value:
                continue
            
            flag_marker = ""
            if flag and flag.upper() in ('H', 'HIGH'):
                flag_marker = "⬆️ HIGH"
            elif flag and flag.upper() in ('L', 'LOW'):
                flag_marker = "⬇️ LOW"
            elif flag and flag.upper() not in ('', 'NORMAL'):
                flag_marker = f"⚠️ {flag}"

            print(
                f"   {name:<30} "
                f"{value:<12} "
                f"{unit:<12} "
                f"{ref_range:<20} "
                f"{flag_marker}"
            )

    # Summary
    summary = data.get("summary", "")
    if summary:
        print(f"\n📝 SUMMARY: {safe_str(summary)}")

    print("\n" + "=" * 60)

    # Raw text fallback
    raw = result.get("raw_text", "")
    if raw:
        print("\n📄 RAW EXTRACTED TEXT:")
        print("-" * 40)
        print(raw[:2000] + "..." if len(raw) > 2000 else raw)
        print("-" * 40)


if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("GLM-OCR — Test Report & Document Information Extractor")
    print("Local inference via Ollama — No API key required!")
    print("=" * 60)

    # Check Ollama connection
    print("\nChecking Ollama connection...")
    models = list_available_models()
    if models:
        print("✓ Ollama is running. Available models:")
        for m in models:
            marker = " ← recommended" if "glm-ocr" in m.lower() else ""
            print(f"  - {m}{marker}")
    else:
        print("✗ Cannot connect to Ollama!")
        print("  1. Install Ollama from: https://ollama.ai")
        print("  2. Run: ollama serve")
        print("  3. Pull GLM-OCR: ollama pull glm-ocr")
        print()

    if not HAS_PIL:
        print("\n⚠️  Pillow not installed — image preprocessing disabled.")
        print("   Install for better results: pip install Pillow")

    # ============== CONFIGURE HERE ==============
    DEFAULT_IMAGE_PATH = r"C:\Users\user\Downloads\sample2.png"
    DEFAULT_MODEL = "glm-ocr"
    DEFAULT_MODE = "report"   # 'report' for test reports (JSON output), 'handwriting' for text only
    # =============================================

    # Parse CLI arguments
    # Usage: python glm_vision_ocr.py <image_path> [--mode report|handwriting] [--model glm-ocr] [--no-preprocess] [--save output.json]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]

    image_path = args[0] if args else DEFAULT_IMAGE_PATH
    model = DEFAULT_MODEL
    mode = DEFAULT_MODE
    do_preprocess = True
    do_stream = True  # Streaming enabled by default
    save_path = None

    # Parse flags
    for i, flag in enumerate(flags):
        if flag == "--mode" and i + 1 < len(flags):
            mode = flags[i + 1]
        elif flag == "--model" and i + 1 < len(flags):
            model = flags[i + 1]
        elif flag == "--no-preprocess":
            do_preprocess = False
        elif flag == "--no-stream":
            do_stream = False
        elif flag == "--save" and i + 1 < len(flags):
            save_path = flags[i + 1]
        elif flag in ("report", "handwriting"):
            mode = flag
        elif not flag.startswith("--"):
            pass  # value for a previous flag

    # Also support --mode in sys.argv directly
    if "--mode" in sys.argv:
        idx = sys.argv.index("--mode")
        if idx + 1 < len(sys.argv):
            mode = sys.argv[idx + 1]
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        if idx + 1 < len(sys.argv):
            model = sys.argv[idx + 1]
    if "--save" in sys.argv:
        idx = sys.argv.index("--save")
        if idx + 1 < len(sys.argv):
            save_path = sys.argv[idx + 1]
    if "--no-preprocess" in sys.argv:
        do_preprocess = False
    if "--no-stream" in sys.argv:
        do_stream = False

    print(f"\n📁 Image:      {image_path}")
    print(f"🤖 Model:      {model}")
    print(f"📋 Mode:       {mode}")
    print(f"🔧 Preprocess: {'Yes' if do_preprocess else 'No'}")
    print(f"📡 Streaming:  {'Yes' if do_stream else 'No'}")

    try:
        if mode == "report":
            # ---- TEST REPORT EXTRACTION ----
            result = extract_test_report(
                image_path,
                model=model,
                preprocess=do_preprocess,
                stream=do_stream,
            )
            print_test_report(result)

            # Optionally save to JSON
            if save_path:
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"\n💾 Saved to: {save_path}")

        else:
            # ---- HANDWRITING / GENERAL OCR ----
            print("\n--- Recognized Text ---")
            result = recognize_handwriting(
                image_path, model=model, output_json=False, stream=do_stream
            )
            print("-" * 40)

    except FileNotFoundError as e:
        print(f"\n❌ {e}")
        print("   Please set DEFAULT_IMAGE_PATH in the script or pass image path as argument.")
    except Exception as e:
        print(f"\n❌ Error: {e}")

    print("\n💡 Usage examples:")
    print('   python glm_vision_ocr.py "report.png"                         # Test report mode (default)')
    print('   python glm_vision_ocr.py "report.png" --mode handwriting      # Handwriting mode')
    print('   python glm_vision_ocr.py "report.png" --save results.json     # Save results to JSON')
    print('   python glm_vision_ocr.py "report.png" --no-preprocess         # Skip image preprocessing')
    print('   python glm_vision_ocr.py "report.png" --no-stream             # Disable streaming (batch mode)')

