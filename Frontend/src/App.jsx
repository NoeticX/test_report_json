import { useState } from 'react';
import './App.css';

function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [fileName, setFileName] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [extractionMethod, setExtractionMethod] = useState('llm'); // 'llm' or 'regex'

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setFileName(selectedFile.name);
      setError('');
    }
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile) {
      setFile(droppedFile);
      setFileName(droppedFile.name);
      setError('');
    }
  };

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);
    setError('');
    const formData = new FormData();
    formData.append('file', file);
    try {
      const response = await fetch(`http://localhost:8001/ocr/extract?extraction_method=${extractionMethod}`, {
        method: 'POST',
        body: formData,
      });
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || 'API error');
      }
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(`Failed to process image: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const downloadJSON = () => {
    if (!result) return;
    const element = document.createElement('a');
    element.href = URL.createObjectURL(
      new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' })
    );
    element.download = `cbc-report-${Date.now()}.json`;
    document.body.appendChild(element);
    element.click();
    document.body.removeChild(element);
  };

  const resetForm = () => {
    setFile(null);
    setFileName('');
    setResult(null);
    setError('');
  };

  return (
    <div className="app-wrapper">
      <header className="app-header">
        <div className="header-content">
          <div className="logo">
            <span className="logo-icon">🔬</span>
            <div className="logo-text">
              <h1>CBC Lab Report OCR</h1>
              <p>Advanced Optical Character Recognition</p>
            </div>
          </div>
          <div className="header-badge">Powered by docTR</div>
        </div>
      </header>

      <main className="main-container">
        <div className="content-wrapper">
          {!result ? (
            <section className="upload-section">
              <div className="upload-card">
                <h2 className="section-heading">📋 Upload Your Lab Report</h2>
                <p className="section-subtext">Supported: PNG, JPG, JPEG</p>

                <div
                  className={`file-drop-zone ${dragActive ? 'active' : ''} ${file ? 'has-file' : ''}`}
                  onDragEnter={handleDrag}
                  onDragLeave={handleDrag}
                  onDragOver={handleDrag}
                  onDrop={handleDrop}
                >
                  <input
                    type="file"
                    id="fileInput"
                    accept="image/png,image/jpeg,image/jpg"
                    onChange={handleFileChange}
                    disabled={loading}
                    className="hidden-input"
                  />
                  <label htmlFor="fileInput" className="drop-label">
                    <span className="drop-icon">📤</span>
                    <span className="drop-text">
                      {fileName ? (
                        <>
                          <strong>✓ {fileName}</strong>
                          <small>Ready to extract</small>
                        </>
                      ) : (
                        <>
                          <strong>Click to upload or drag & drop</strong>
                          <small>Your lab report image</small>
                        </>
                      )}
                    </span>
                  </label>
                </div>

                <div className="extraction-method-selector">
                  <label className="method-label">Extraction Method:</label>
                  <div className="toggle-container">
                    <button
                      className={`method-btn ${extractionMethod === 'llm' ? 'active' : ''}`}
                      onClick={() => setExtractionMethod('llm')}
                      disabled={loading}
                    >
                      🤖 LLM (AI-based)
                    </button>
                    <button
                      className={`method-btn ${extractionMethod === 'regex' ? 'active' : ''}`}
                      onClick={() => setExtractionMethod('regex')}
                      disabled={loading}
                    >
                      🔤 Regex Pattern
                    </button>
                  </div>
                </div>

                <button
                  onClick={handleUpload}
                  disabled={loading || !file}
                  className={`extract-button ${loading ? 'loading' : ''}`}
                >
                  {loading ? (
                    <>
                      <span className="spinner"></span> Processing...
                    </>
                  ) : (
                    <>🚀 Extract Data</>
                  )}
                </button>
              </div>
            </section>
          ) : (
            <section className="results-section">
              <div className="results-header">
                <div>
                  <h2 className="section-heading">✨ Extraction Complete</h2>
                  <p className="section-subtext">File: {result.filename}</p>
                  <p className="section-subtext">Method: {result.extraction_method?.toUpperCase() || 'N/A'}</p>
                  {result.timing && (
                    <p className="section-subtext timing-info">
                      ⏱️ Total: {result.timing.total_duration}s 
                      (OCR: {result.timing.ocr_duration}s, Extraction: {result.timing.cbc_extraction_duration}s)
                    </p>
                  )}
                </div>
                <button onClick={resetForm} className="reset-btn">
                  ↻ Upload Another
                </button>
              </div>

              {result.cbc_data && Object.keys(result.cbc_data).length > 0 && (
                <div className="cbc-results">
                  <h3 className="results-title">📊 CBC Test Results</h3>
                  <div className="cbc-grid">
                    {Object.entries(result.cbc_data).map(([key, data]) => (
                      <div key={key} className="cbc-result-card">
                        <div className="card-label">{key.replace(/_/g, ' ')}</div>
                        <div className="card-value">{data.value}</div>
                        {data.unit && <div className="card-unit">{data.unit}</div>}
                        {data.reference_range && (
                          <div className="card-reference">Ref: {data.reference_range}</div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="full-text-section">
                <div className="section-toolbar">
                  <h3 className="results-title">📝 Full Extracted Text</h3>
                  <button onClick={downloadJSON} className="download-btn">
                    ⬇️ Download JSON
                  </button>
                </div>
                <textarea
                  value={result.full_text}
                  readOnly
                  className="full-text-box"
                />
              </div>

              <div className="raw-json-section">
                <div className="section-toolbar">
                  <h3 className="results-title">🧾 Raw JSON Response</h3>
                </div>
                <pre className="json-box">{JSON.stringify(result, null, 2)}</pre>
              </div>
            </section>
          )}

          {error && (
            <div className="error-container">
              <div className="error-icon">⚠️</div>
              <div className="error-content">
                <strong>Error</strong>
                <p>{error}</p>
              </div>
            </div>
          )}
        </div>
      </main>

      <footer className="app-footer">
        <p>🧬 CBC Lab Report OCR • Powered by docTR • Made with ❤️ for healthcare</p>
      </footer>
    </div>
  );
}

export default App;
