# CBC Lab Report OCR System

A full-stack application for extracting text from CBC (Complete Blood Count) lab report images using OCR technology.

## Project Structure

```
.
├── backend/            # FastAPI backend with docTR OCR
│   ├── main.py         # Main FastAPI application
│   ├── requirements.txt
│   └── README.md
├── Frontend/           # React frontend (Vite)
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
└── PROJECT_README.md
```

## Features

- **Backend (FastAPI + docTR)**
  - RESTful API endpoint for image upload
  - OCR processing using docTR (Document Text Recognition)
  - Extracts structured text from CBC lab reports
  - Parses common CBC parameters (hemoglobin, WBC, RBC, platelets, etc.)
  - Returns JSON with full text and structured data

- **Frontend (React + Vite)**
  - Clean, modern UI for file upload
  - Support for PNG and JPG images
  - Real-time processing status
  - Displays extracted JSON in formatted textarea
  - Error handling with user-friendly messages

## Setup Instructions

### Backend Setup

1. Navigate to the backend directory:
```powershell
cd backend
```

2. Create a Python virtual environment:
```powershell
python -m venv venv
```

3. Activate the virtual environment:
```powershell
.\venv\Scripts\activate
```

4. Install Python dependencies:
```powershell
pip install -r requirements.txt
```

Note: The first time you run the app, docTR will download the OCR model (~150MB). This is a one-time download.

5. Start the FastAPI server:
```powershell
python main.py
```

The API will be available at http://localhost:8000
- API Documentation: http://localhost:8000/docs
- Alternative Docs: http://localhost:8000/redoc

### Frontend Setup

1. Open a new terminal and navigate to the frontend directory:
```powershell
cd Frontend
```

2. Install Node.js dependencies:
```powershell
npm install
```

3. Start the development server:
```powershell
npm run dev
```

The frontend will be available at http://localhost:5173

## Usage

1. Make sure both backend and frontend servers are running
2. Open http://localhost:5173 in your browser
3. Click "Choose File" and select a CBC lab report image (PNG or JPG)
4. Click "Upload & Extract" button
5. Wait for processing (may take a few seconds)
6. View the extracted JSON data in the textarea below

## API Endpoints

### `GET /`
Health check endpoint
- Returns: `{"message": "CBC Lab Report OCR API", "status": "running"}`

### `POST /ocr/extract`
Extract text from CBC lab report image

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: `file` (image file)

**Response:**
```json
{
  "filename": "cbc_report.jpg",
  "pages": [
    {
      "page_number": 1,
      "blocks": [
        {
          "text": "Complete Blood Count Report..."
        }
      ]
    }
  ],
  "full_text": "Complete Blood Count Report...",
  "cbc_data": {
    "hemoglobin": "14.5",
    "wbc": "7.2",
    "rbc": "4.8",
    "platelets": "250"
  }
}
```

## Technologies Used

### Backend
- **FastAPI**: Modern, fast web framework for building APIs
- **docTR**: Document Text Recognition library (PyTorch)
- **Pillow**: Python Imaging Library for image processing
- **Uvicorn**: ASGI server for FastAPI

### Frontend
- **React**: UI library for building user interfaces
- **Vite**: Fast build tool and development server
- **CSS3**: Modern styling

## Development

### Backend Development
```powershell
cd backend
.\venv\Scripts\activate
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend Development
```powershell
npm run dev
```

### Building for Production

Frontend:
```powershell
npm run build
npm run preview
```

Backend:
```powershell
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Troubleshooting

### Backend Issues

1. **ImportError: No module named 'doctr'**
   - Make sure virtual environment is activated
   - Run: `pip install -r requirements.txt`

2. **CORS errors**
   - Check that CORS middleware is properly configured in main.py
   - Make sure frontend URL is in `allow_origins` list

3. **Model download fails**
   - Ensure you have stable internet connection
   - docTR needs to download pretrained models on first run

### Frontend Issues

1. **API connection failed**
   - Make sure backend is running on http://localhost:8000
   - Check browser console for CORS errors
   - Verify the API endpoint URL in App.jsx

2. **Port already in use**
   - Vite will automatically try the next available port
   - Or specify a different port: `npm run dev -- --port 3000`

## Notes

- The OCR model is loaded once when the backend starts, so first startup may take longer
- Larger images may take longer to process
- For production, update CORS settings to restrict allowed origins
- The CBC data parser uses simple regex patterns - may need enhancement for different report formats

## License

This project is for educational/demonstration purposes.
