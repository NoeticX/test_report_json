import React, { useState } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [ocrResult, setOcrResult] = useState(null);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('structured');
  const [refining, setRefining] = useState(false);
  const [ocrEngine, setOcrEngine] = useState('paddleocr');

  const API_URL = 'http://localhost:8002';

  const getErrorMessage = (err) => {
    const detail = err.response?.data?.detail;
    if (!detail) return err.message || 'An unknown error occurred';
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) return detail.map(d => d.msg || JSON.stringify(d)).join('; ');
    return JSON.stringify(detail);
  };

  const handleFileSelect = (event) => {
    const file = event.target.files[0];
    if (!file) return;

    // Validate file type
    if (!file.type.startsWith('image/')) {
      setError('Please upload an image file (PNG/JPG)');
      setSelectedFile(null);
      setPreview(null);
      return;
    }

    setSelectedFile(file);
    setError(null);

    // Create preview
    const reader = new FileReader();
    reader.onloadend = () => {
      setPreview(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const handleUpload = async () => {
    if (!selectedFile) {
      setError('Please select a file first');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);
      formData.append('ocr_engine', ocrEngine);

      // Step 1: OCR only (no extraction yet)
      const ocrResponse = await axios.post(`${API_URL}/api/ocr`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setOcrResult({
        raw_lines: ocrResponse.data.raw_lines,
        structured_data: ocrResponse.data.structured_data || null,
        extraction_method: ocrResponse.data.extraction_method || 'ocr_only',
        ocr_engine: ocrResponse.data.ocr_engine || ocrEngine,
        timing: {
          ocr_time: ocrResponse.data.timing.ocr_time,
          extraction_time: ocrResponse.data.timing.extraction_time,
          total_time: ocrResponse.data.timing.total_time
        }
      });
      setActiveTab(ocrResponse.data.structured_data ? 'structured' : 'raw');
    } catch (err) {
      setError(getErrorMessage(err));
      console.error('Error:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleRefineWithOllama = async () => {
    if (!ocrResult || !ocrResult.raw_lines) {
      setError('No OCR data available');
      return;
    }

    setRefining(true);
    setError(null);

    try {
      const response = await axios.post(`${API_URL}/api/refine-with-ollama`, {
        raw_lines: ocrResult.raw_lines,
        structured_data: ocrResult.structured_data
      }, {
        headers: {
          'Content-Type': 'application/json',
        },
      });

      setOcrResult({
        ...ocrResult,
        structured_data: response.data.structured_data,
        extraction_method: response.data.extraction_method,
        ollama_timing: response.data.timing,
        warning: response.data.warning
      });
      setActiveTab('structured');
    } catch (err) {
      setError(getErrorMessage(err));
      console.error('Error:', err);
    } finally {
      setRefining(false);
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setPreview(null);
    setOcrResult(null);
    setError(null);
    setActiveTab('structured');
    setRefining(false);
  };

  return (
    <div className="app-container">
      <div className="card">
        <h1 className="title">CBC Lab Report OCR Extractor</h1>
        <p className="subtitle">Upload a CBC lab report image and extract structured data</p>

        {/* File Upload Section */}
        <div className="upload-section">
          <div className="file-input-wrapper">
            <input
              type="file"
              id="file-input"
              accept="image/*"
              onChange={handleFileSelect}
              disabled={loading}
            />
            <label htmlFor="file-input" className="file-input-label">
              📁 Choose Image File
            </label>
          </div>

          {/* Preview */}
          {preview && (
            <div className="preview-container">
              <p className="preview-label">Preview:</p>
              <img src={preview} alt="Preview" className="preview-image" />
            </div>
          )}

          <div className="ocr-engine-selector">
            <label className="ocr-engine-option">
              <input
                type="radio"
                name="ocr-engine"
                value="paddleocr"
                checked={ocrEngine === 'paddleocr'}
                onChange={(e) => setOcrEngine(e.target.value)}
                disabled={loading || refining}
              />
              <span>PaddleOCR</span>
            </label>
            <label className="ocr-engine-option">
              <input
                type="radio"
                name="ocr-engine"
                value="lighton"
                checked={ocrEngine === 'lighton'}
                onChange={(e) => setOcrEngine(e.target.value)}
                disabled={loading || refining}
              />
              <span>LightOn OCR</span>
            </label>
          </div>

          {/* Ollama Refinement */}
          {ocrResult && ocrResult.extraction_method === 'ocr_only' && (
            <div className="llm-toggle-container">
              <button
                onClick={handleRefineWithOllama}
                disabled={refining || !ocrResult}
                className="btn btn-refine-ollama"
              >
                {refining ? '⏳ Converting to JSON...' : '🤖 Convert to JSON with Ollama'}
              </button>
              <p className="refine-note">Convert raw OCR text to structured JSON format using Ollama</p>
            </div>
          )}

          {/* Buttons */}
          <div className="button-group">
            <button
              onClick={handleUpload}
              disabled={!selectedFile || loading}
              className="btn btn-primary"
            >
              {loading ? '⏳ Processing...' : '🚀 Extract Data'}
            </button>
            {(selectedFile || ocrResult) && (
              <button onClick={handleClear} className="btn btn-secondary">
                Clear
              </button>
            )}
          </div>
        </div>

        {/* Error Message */}
        {error && (
          <div className="error-message">
            <span>❌</span> {error}
          </div>
        )}

        {/* Extraction Method */}
        {ocrResult && (
          <div className="extraction-method">
            <strong>📊 Method:</strong> {ocrResult.extraction_method === 'lighton_json' ? '💡 LightOn Direct JSON' : ocrResult.extraction_method === 'ollama' ? '🤖 Ollama (AI-Refined)' : ocrResult.extraction_method === 'ocr_only' ? '📝 OCR Only' : ocrResult.extraction_method === 'regex_fallback' ? '🔁 Regex Fallback' : '🔧 Regex'}
            {ocrResult.ocr_engine && (
              <div className="engine-badge">
                🔍 {ocrResult.ocr_engine === 'lighton' ? 'LightOn OCR' : 'PaddleOCR'}
              </div>
            )}
            {ocrResult.warning && (
              <div className="warning-message">
                ⚠️ {ocrResult.warning}
              </div>
            )}
            {ocrResult.timing && (
              <div className="timing-info">
                <strong>⏱️ Timing:</strong> OCR: {ocrResult.timing.ocr_time}s{ocrResult.timing.extraction_time !== undefined && ` | Extraction: ${ocrResult.timing.extraction_time}s`} | Total: {ocrResult.timing.total_time}s
                {ocrResult.ollama_timing && ` | Ollama: ${ocrResult.ollama_timing.extraction_time}s`}
              </div>
            )}
          </div>
        )}

        {/* Results Section */}
        {ocrResult && (
          <div className="results-section">
            <div className="tabs">
              <button
                className={`tab-btn ${activeTab === 'structured' ? 'active' : ''}`}
                onClick={() => setActiveTab('structured')}
              >
                Structured Data
              </button>
              <button
                className={`tab-btn ${activeTab === 'raw' ? 'active' : ''}`}
                onClick={() => setActiveTab('raw')}
              >
                Raw Text
              </button>
            </div>

            {activeTab === 'structured' && (
              <div className="tab-content">
                <h2>Extracted Information</h2>

                {!ocrResult.structured_data && (
                  <p className="no-data">No structured data yet. Click "Convert to JSON with Ollama" to extract.</p>
                )}

                {/* Patient Info */}
                {ocrResult.structured_data && <div className="section">
                  <h3 className="section-title">👤 Patient Information</h3>
                  <div className="info-grid">
                    <div className="info-item">
                      <label>Name:</label>
                      <p>{ocrResult.structured_data?.patient?.name || 'Not found'}</p>
                    </div>
                    <div className="info-item">
                      <label>Age:</label>
                      <p>{ocrResult.structured_data?.patient?.age || 'Not found'}</p>
                    </div>
                    <div className="info-item">
                      <label>Sex:</label>
                      <p>{ocrResult.structured_data?.patient?.sex || 'Not found'}</p>
                    </div>
                  </div>
                </div>}

                {/* Test Results */}
                {ocrResult.structured_data && <div className="section">
                  <h3 className="section-title">🔬 Test Results</h3>
                  {ocrResult.structured_data?.tests && ocrResult.structured_data.tests.length > 0 ? (
                    <table className="results-table">
                      <thead>
                        <tr>
                          <th>Test Name</th>
                          <th>Value</th>
                          <th>Unit</th>
                          <th>Reference Range</th>
                          <th>Flag</th>
                        </tr>
                      </thead>
                      <tbody>
                        {ocrResult.structured_data.tests.map((test, index) => (
                          <tr key={index} className={test.flag === 'H' ? 'flag-high' : test.flag === 'L' ? 'flag-low' : ''}>
                            <td>{test.name}</td>
                            <td><strong>{test.value}</strong></td>
                            <td>{test.unit || '—'}</td>
                            <td>{test.reference || '—'}</td>
                            <td className={test.flag ? 'flag-cell' : ''}>{test.flag === 'H' ? '🔴 High' : test.flag === 'L' ? '🔵 Low' : '✅'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : (
                    <p className="no-data">No test results extracted</p>
                  )}
                </div>}

                {/* Raw JSON Output */}
                {ocrResult.structured_data && <div className="section">
                  <h3 className="section-title">📋 Raw JSON Output</h3>
                  <textarea
                    className="json-textarea"
                    value={JSON.stringify(ocrResult.structured_data, null, 2)}
                    readOnly
                  />
                </div>}
              </div>
            )}

            {activeTab === 'raw' && (
              <div className="tab-content">
                <h2>Raw OCR Text</h2>
                <div className="section">
                  <h3 className="section-title">📝 Extracted Lines</h3>
                  <textarea
                    className="json-textarea"
                    value={(ocrResult.raw_lines || []).join('\n')}
                    readOnly
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Footer */}
      <footer className="footer">
        <p>Powered by PaddleOCR v5 | FastAPI Backend</p>
      </footer>
    </div>
  );
}

export default App;
