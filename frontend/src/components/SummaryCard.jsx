export default function SummaryCard({ summary, wordCount }) {
  const copyToClipboard = () => {
    navigator.clipboard.writeText(summary);
    alert("Copied to clipboard!");
  };

  return (
    <div className="summary-card">
      <div className="summary-header">
        <h2 className="summary-title">
          <span className="summary-icon">✨</span>
          Summary Result
        </h2>
        <div className="summary-stats">
          <span className="stat-badge">{wordCount} words</span>
        </div>
      </div>
      <div className="summary-content">
        <p>{summary}</p>
      </div>
      <div className="summary-actions">
        <button onClick={copyToClipboard} className="action-btn copy-btn">
          <span>📋</span> Copy
        </button>
        <a
          href={`data:text/plain;charset=utf-8,${encodeURIComponent(summary)}`}
          download="summary.txt"
          className="action-btn download-btn"
        >
          <span>💾</span> Download
        </a>
      </div>
    </div>
  );
}
