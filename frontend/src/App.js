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
  const [useLLM, setUseLLM] = useState(false);

  const API_URL = 'http://localhost:8002';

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
      formData.append('use_llm', useLLM);

      const response = await axios.post(`${API_URL}/api/extract-cbc`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setOcrResult(response.data);
      setActiveTab('structured');
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        err.message ||
        'An error occurred while processing the image'
      );
      console.error('Error:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setPreview(null);
    setOcrResult(null);
    setError(null);
    setActiveTab('structured');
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

          {/* Ollama Toggle */}
          <div className="llm-toggle-container">
            <label className="llm-toggle">
              <input
                type="checkbox"
                checked={useLLM}
                onChange={(e) => setUseLLM(e.target.checked)}
                disabled={loading}
              />
              <span>🤖 Use Ollama (AI-powered extraction)</span>
            </label>
            {useLLM && (
              <p className="llm-note">Note: Ollama must be running on localhost:11434</p>
            )}
          </div>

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
            <strong>📊 Extraction Method:</strong> {ocrResult.extraction_method === 'ollama' ? '🤖 Ollama (AI)' : '🔧 Regex (Pattern-based)'}
            {ocrResult.timing && (
              <div className="timing-info">
                <strong>⏱️ Timing:</strong> OCR: {ocrResult.timing.ocr_time}s | Extraction: {ocrResult.timing.extraction_time}s | Total: {ocrResult.timing.total_time}s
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

                {/* Patient Info */}
                <div className="section">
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
                </div>

                {/* Test Results */}
                <div className="section">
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
                </div>

                {/* Raw JSON Output */}
                <div className="section">
                  <h3 className="section-title">📋 Raw JSON Output</h3>
                  <textarea
                    className="json-textarea"
                    value={JSON.stringify(ocrResult.structured_data, null, 2)}
                    readOnly
                  />
                </div>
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
