export default function History({ history }) {
  return (
    <div style={{ marginTop: 30 }}>
      <h3>🕑 History</h3>
      <ul>
        {history.map((item, idx) => (
          <li key={idx} style={{ marginBottom: 10 }}>
            {item}
          </li>
        ))}
      </ul>
    </div>
  );
}
