import React, { useState, useCallback } from 'react';
import axios from 'axios';
import './App.css';

const API_URL = 'http://localhost:8000';

// Check if API is reachable
const checkApiHealth = async () => {
  try {
    const response = await axios.get(`${API_URL}/health`, { timeout: 5000 });
    return response.data.status === 'healthy' || response.data.status === 'degraded';
  } catch {
    return false;
  }
};

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [apiStatus, setApiStatus] = useState('checking');
  const [viewMode, setViewMode] = useState('table'); // 'table' or 'json'

  // Handle file selection
  const handleFileSelect = useCallback((file) => {
    if (!file) return;
    
    if (!file.type.startsWith('image/')) {
      setError('Please select an image file (PNG, JPG, etc.)');
      return;
    }

    setSelectedFile(file);
    setError(null);
    setResult(null);

    // Create preview
    const reader = new FileReader();
    reader.onload = (e) => setPreview(e.target.result);
    reader.readAsDataURL(file);
  }, []);

  // Handle drag events
  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  }, []);

  // Handle drop
  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  }, [handleFileSelect]);

  // Handle file input change
  const handleInputChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelect(e.target.files[0]);
    }
  };

  // Check API status on mount and periodically
  React.useEffect(() => {
    const checkStatus = async () => {
      const isHealthy = await checkApiHealth();
      setApiStatus(isHealthy ? 'online' : 'offline');
    };
    checkStatus();
    const interval = setInterval(checkStatus, 10000); // Check every 10s
    return () => clearInterval(interval);
  }, []);

  // Submit image for OCR processing
  const handleSubmit = async () => {
    if (!selectedFile) {
      setError('Please select an image first');
      return;
    }

    // Check API before submitting
    const isHealthy = await checkApiHealth();
    if (!isHealthy) {
      setError('API server is not responding. Please ensure it\'s running on port 8000.');
      setApiStatus('offline');
      return;
    }
    setApiStatus('online');

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('preprocess', 'true');

    try {
      const response = await axios.post(`${API_URL}/ocr`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        timeout: 600000, // 10 minute timeout for OCR processing (CPU can be very slow)
      });

      setResult(response.data);
      setApiStatus('online');
    } catch (err) {
      console.error('OCR Error:', err);
      if (err.code === 'ECONNABORTED') {
        setError('Request timed out. The image may be too complex or the server is busy.');
      } else if (err.response) {
        setError(err.response.data.detail || 'Server error occurred');
      } else if (err.request) {
        setError('Cannot connect to API server. Make sure it\'s running on port 8000.');
        setApiStatus('offline');
      } else {
        setError(err.message);
      }
    } finally {
      setLoading(false);
    }
  };

  // Clear everything
  const handleClear = () => {
    setSelectedFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
    // Reset file input so same file can be selected again
    const fileInput = document.getElementById('file-input');
    if (fileInput) fileInput.value = '';
  };

  // Format JSON for display
  const formatJSON = (data) => {
    return JSON.stringify(data, null, 2);
  };

  return (
    <div className="app">
      <header className="header">
        <h1>🔬 GLM Vision OCR</h1>
        <p>Upload a CBC Lab Report image to extract data as JSON</p>
      </header>

      <main className="main-content">
        {/* Upload Section */}
        <section className="upload-section">
          <div
            className={`upload-area ${dragActive ? 'drag-active' : ''} ${selectedFile ? 'has-file' : ''}`}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            onClick={() => document.getElementById('file-input').click()}
          >
            <input
              type="file"
              id="file-input"
              accept="image/*"
              onChange={handleInputChange}
              style={{ display: 'none' }}
            />
            
            {preview ? (
              <div className="preview-container">
                <img src={preview} alt="Preview" className="preview-image" />
                <p className="file-name">{selectedFile?.name}</p>
              </div>
            ) : (
              <div className="upload-prompt">
                <span className="upload-icon">📷</span>
                <p className="upload-text">Drag & drop CBC report image here</p>
                <p className="upload-hint">or click to browse (PNG, JPG)</p>
              </div>
            )}
          </div>

          <div className="button-group">
            <button
              className="btn btn-primary"
              onClick={handleSubmit}
              disabled={!selectedFile || loading}
            >
              {loading ? (
                <>
                  <span className="spinner"></span>
                  Processing...
                </>
              ) : (
                <>🔍 Extract Data</>
              )}
            </button>
            
            <button
              className="btn btn-secondary"
              onClick={handleClear}
              disabled={loading}
            >
              🗑️ Clear
            </button>
          </div>
        </section>

        {/* Error Display */}
        {error && (
          <div className="error-box">
            <span>❌</span>
            <span>{error}</span>
          </div>
        )}

        {/* Results Section */}
        <section className="results-section">
          <div className="results-header">
            <h2>📊 Results</h2>
            {result && result.success && (
              <div className="view-toggle">
                <button 
                  className={`toggle-btn ${viewMode === 'table' ? 'active' : ''}`}
                  onClick={() => setViewMode('table')}
                >
                  📋 Table
                </button>
                <button 
                  className={`toggle-btn ${viewMode === 'json' ? 'active' : ''}`}
                  onClick={() => setViewMode('json')}
                >
                  {'{ }'} JSON
                </button>
              </div>
            )}
          </div>
          
          {loading && (
            <div className="loading-box">
              <div className="spinner-large"></div>
              <p>Processing image with OCR...</p>
              <p className="loading-hint">This may take 30-60 seconds on CPU</p>
            </div>
          )}

          {result && !loading && (
            <div className="result-container">
              {result.success ? (
                <>
                  <div className="success-badge">
                    ✅ {result.message}
                  </div>
                  
                  {viewMode === 'table' ? (
                    <div className="table-view">
                      {/* Patient Info */}
                      {result.data?.structured_data?.patient && (
                        <div className="info-card">
                          <h3>👤 Patient Information</h3>
                          <div className="info-grid">
                            {result.data.structured_data.patient.name && (
                              <div className="info-item">
                                <span className="label">Name:</span>
                                <span className="value">{result.data.structured_data.patient.name}</span>
                              </div>
                            )}
                            {result.data.structured_data.patient.age && (
                              <div className="info-item">
                                <span className="label">Age:</span>
                                <span className="value">{result.data.structured_data.patient.age}</span>
                              </div>
                            )}
                            {result.data.structured_data.patient.sex && (
                              <div className="info-item">
                                <span className="label">Sex:</span>
                                <span className="value">{result.data.structured_data.patient.sex}</span>
                              </div>
                            )}
                            {result.data.structured_data.patient.date && (
                              <div className="info-item">
                                <span className="label">Date:</span>
                                <span className="value">{result.data.structured_data.patient.date}</span>
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Test Results Table */}
                      {result.data?.structured_data?.tests && result.data.structured_data.tests.length > 0 && (
                        <div className="tests-card">
                          <h3>🧪 Test Results ({result.data.structured_data.tests.length} tests)</h3>
                          <div className="table-wrapper">
                            <table className="results-table">
                              <thead>
                                <tr>
                                  <th>#</th>
                                  <th>Test Name</th>
                                  <th>Value</th>
                                  <th>Unit</th>
                                  <th>Reference Range</th>
                                  <th>Flag</th>
                                </tr>
                              </thead>
                              <tbody>
                                {result.data.structured_data.tests.map((test, index) => (
                                  <tr key={index} className={test.flag ? 'flagged' : ''}>
                                    <td className="row-num">{index + 1}</td>
                                    <td className="test-name">{test.name || '-'}</td>
                                    <td className="test-value">{test.value || '-'}</td>
                                    <td className="test-unit">{test.unit || '-'}</td>
                                    <td className="test-ref">{test.reference || '-'}</td>
                                    <td className={`test-flag ${test.flag?.toLowerCase()}`}>
                                      {test.flag || '-'}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}

                      {(!result.data?.structured_data?.tests || result.data.structured_data.tests.length === 0) && (
                        <div className="no-tests">
                          ⚠️ No test results extracted. Try a clearer image.
                        </div>
                      )}
                    </div>
                  ) : (
                    <textarea
                      className="json-output"
                      value={formatJSON(result.data?.structured_data || {})}
                      readOnly
                      rows={20}
                    />
                  )}

                  {result.data?.raw_text && (
                    <>
                      <h3 style={{ marginTop: '1rem' }}>📝 Raw OCR Text</h3>
                      <textarea
                        className="json-output"
                        value={result.data.raw_text}
                        readOnly
                        rows={10}
                      />
                    </>
                  )}
                  
                  <button
                    className="btn btn-copy"
                    onClick={() => {
                      navigator.clipboard.writeText(formatJSON(result.data?.structured_data || {}));
                      alert('JSON copied to clipboard!');
                    }}
                  >
                    📋 Copy JSON
                  </button>
                </>
              ) : (
                <div className="error-box">
                  <span>❌</span>
                  <span>Processing failed</span>
                </div>
              )}
            </div>
          )}

          {!result && !loading && (
            <div className="empty-state">
              <span className="empty-icon">📄</span>
              <p>Upload an image and click "Extract Data" to see results</p>
            </div>
          )}
        </section>
      </main>

      <footer className="footer">
        <p>
          <span className={`api-status ${apiStatus}`}>
            {apiStatus === 'online' ? '🟢' : apiStatus === 'offline' ? '🔴' : '🟡'} API: {apiStatus}
          </span>
          {' | '}
          Powered by Ollama & GLM-OCR | <code>http://localhost:8000/docs</code>
        </p>
      </footer>
    </div>
  );
}

export default App;
