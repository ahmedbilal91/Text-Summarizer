import { useState } from "react";
import { summarizeText, summarizeURL, summarizeFile } from "./utils/api";
import SummaryCard from "./components/SummaryCard";
import History from "./components/History";
import "./App.css";

export default function App() {
  const [inputType, setInputType] = useState("text");
  const [text, setText] = useState("");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState(null);
  const [summary, setSummary] = useState("");
  const [loading, setLoading] = useState(false);
  const [length, setLength] = useState("medium");
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");

  const countWords = (str) => {
    return str.trim().split(/\s+/).filter(word => word.length > 0).length;
  };

  const inputWordCount = inputType === "text" ? countWords(text) : 0;
  const summaryWordCount = countWords(summary);

  const handleSummarize = async () => {
    setError(""); // Clear previous errors
    
    if (inputType === "text") {
      if (!text.trim()) {
        setError("Please enter some text!");
        return;
      }
      if (text.trim().length < 50) {
        setError("Please enter at least 50 characters of text!");
        return;
      }
      const words = text.trim().split(/\s+/).filter(Boolean);
      if (words.length < 10) {
        setError("Please enter at least 10 words of meaningful text!");
        return;
      }
      // Check if input is just punctuation/special characters
      if (!/[a-zA-Z0-9]/.test(text)) {
        setError("Please enter meaningful text content!");
        return;
      }
      const vowelWords = words.filter(w => /[aeiouAEIOU]/.test(w));
      if (vowelWords.length / words.length < 0.6) {
        setError("Text looks gibberish. Please provide clearer content.");
        return;
      }
    }
    if (inputType === "url" && !url.trim()) {
      setError("Please enter a URL!");
      return;
    }
    if (inputType === "file" && !file) {
      setError("Please select a file!");
      return;
    }

    setLoading(true);
    try {
      let result = "";
      if (inputType === "text") result = await summarizeText(text, length);
      if (inputType === "url") result = await summarizeURL(url, length);
      if (inputType === "file") result = await summarizeFile(file, length);

      setSummary(result);
      setHistory([result, ...history]);
    } catch (err) {
      console.error(err);
      setError(err.response?.data?.detail || "Something went wrong!");
    }
    setLoading(false);
  };

  return (
    <div className="app-container">
      <div className="header">
        <h1 className="title">
          <span className="icon">🧠</span>
          AI Text Summarizer
        </h1>
        <p className="subtitle">Transform long texts into concise summaries with AI</p>
      </div>

      <div className="main-card">
        <div className="input-section">
          <div className="input-type-selector">
            <label className={`radio-button ${inputType === "text" ? "active" : ""}`}>
              <input
                type="radio"
                value="text"
                checked={inputType === "text"}
                onChange={() => {
                  setInputType("text");
                  setError(""); // Clear error on input type change
                }}
              />
              <span className="radio-label">📝 Text</span>
            </label>
            <label className={`radio-button ${inputType === "url" ? "active" : ""}`}>
              <input
                type="radio"
                value="url"
                checked={inputType === "url"}
                onChange={() => {
                  setInputType("url");
                  setError(""); // Clear error on input type change
                }}
              />
              <span className="radio-label">🔗 URL</span>
            </label>
            <label className={`radio-button ${inputType === "file" ? "active" : ""}`}>
              <input
                type="radio"
                value="file"
                checked={inputType === "file"}
                onChange={() => {
                  setInputType("file");
                  setError(""); // Clear error on input type change
                }}
              />
              <span className="radio-label">📄 File</span>
            </label>
          </div>

          <div className="input-area">
            {inputType === "text" && (
              <div className="text-input-wrapper">
                <textarea
                  rows="12"
                  value={text}
                  onChange={(e) => {
                    setText(e.target.value);
                    setError(""); // Clear error on input change
                  }}
                  placeholder="Paste your article, essay, or any text here..."
                  className="text-input"
                />
                <div className="word-count">
                  <span className="count-badge">{inputWordCount} words</span>
                </div>
              </div>
            )}

            {inputType === "url" && (
              <div className="url-input-wrapper">
                <input
                  type="text"
                  value={url}
                  onChange={(e) => {
                    setUrl(e.target.value);
                    setError(""); // Clear error on input change
                  }}
                  placeholder="https://example.com/article"
                  className="url-input"
                />
                <span className="input-hint">Enter any article or webpage URL</span>
              </div>
            )}

            {inputType === "file" && (
              <div className="file-input-wrapper">
                <label className="file-upload-label">
                  <input
                    type="file"
                    accept=".pdf,.txt,.docx"
                    onChange={(e) => {
                      setFile(e.target.files[0]);
                      setError(""); // Clear error on file selection
                    }}
                    className="file-input-hidden"
                  />
                  <div className="file-upload-box">
                    <span className="upload-icon">📎</span>
                    <span className="upload-text">
                      {file ? file.name : "Click to select a file"}
                    </span>
                  </div>
                </label>
                <span className="input-hint">Supported: PDF, TXT, DOCX</span>
              </div>
            )}
          </div>

          <div className="controls">
            <div className="length-selector">
              <label className="control-label">Summary Length:</label>
              <div className="length-buttons">
                <button
                  className={`length-btn ${length === "short" ? "active" : ""}`}
                  onClick={() => setLength("short")}
                >
                  Short
                </button>
                <button
                  className={`length-btn ${length === "medium" ? "active" : ""}`}
                  onClick={() => setLength("medium")}
                >
                  Medium
                </button>
                <button
                  className={`length-btn ${length === "long" ? "active" : ""}`}
                  onClick={() => setLength("long")}
                >
                  Long
                </button>
              </div>
            </div>

            <button
              onClick={handleSummarize}
              disabled={loading}
              className={`summarize-button ${loading ? "loading" : ""}`}
            >
              {loading ? (
                <>
                  <span className="spinner"></span>
                  Processing...
                </>
              ) : (
                <>
                  <span className="button-icon">✨</span>
                  Summarize
                </>
              )}
            </button>
          </div>

          {error && (
            <div className="error-message">
              <span className="error-icon">⚠️</span>
              <span>{error}</span>
            </div>
          )}
        </div>
      </div>

      {summary && <SummaryCard summary={summary} wordCount={summaryWordCount} />}
      {history.length > 0 && <History history={history} />}
    </div>
  );
}
