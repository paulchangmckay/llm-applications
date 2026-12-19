import { useEffect, useState } from "react";

function useApi(url) {
  const [state, setState] = useState({ data: null, error: null });
  useEffect(() => {
    let live = true;
    setState({ data: null, error: null });
    fetch(url)
      .then(async (r) => {
        const body = await r.json();
        if (!r.ok) throw new Error(body.error || r.statusText);
        return body;
      })
      .then((data) => live && setState({ data, error: null }))
      .catch((e) => live && setState({ data: null, error: e.message }));
    return () => { live = false; };
  }, [url]);
  return state;
}

const fmt = (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d));
const when = (t) => (t || "").replace("T", " ").replace("Z", "");

function Loading({ state, children }) {
  if (state.error) return <p className="error">{state.error}</p>;
  if (!state.data) return <p className="muted">Loading…</p>;
  return children(state.data);
}

function Summary() {
  const s = useApi("/api/summary");
  if (!s.data) return <div className="strip" />;
  const d = s.data;
  return (
    <div className="strip">
      <span><b>{d.runs}</b> runs</span>
      <span><b>{d.by_status.api_error || 0}</b> errors</span>
      <span><b>{d.by_status.no_answer || 0}</b> no answer</span>
      <span><b>{d.avg_total_ms ?? "–"}</b> ms avg</span>
      <span><b>{d.total_tokens}</b> tokens</span>
    </div>
  );
}

function Field({ label, children }) {
  return <><dt>{label}</dt><dd>{children ?? "–"}</dd></>;
}

function RunDetail({ id, onBack }) {
  const s = useApi(`/api/runs/${id}`);
  return (
    <div>
      <button onClick={onBack}>← Runs</button>
      <Loading state={s}>{(r) => (
        <>
          <h2>{r.question}</h2>
          {r.error_message && <p className="error">{r.error_message}</p>}
          <dl>
            <Field label="Run">{r.run_id}</Field>
            <Field label="Time">{when(r.created_at)}</Field>
            <Field label="Session">{r.session_id}</Field>
            <Field label="Searched for">{r.rewritten_query}</Field>
            <Field label="Status">{r.status}</Field>
            <Field label="Answerable">{r.answerable == null ? null : String(!!r.answerable)}</Field>
            <Field label="Used excerpts">{r.used_excerpts}</Field>
            <Field label="Finish reason">{r.finish_reason}</Field>
            <Field label="Time (ms)">{`retrieval ${r.retrieval_ms ?? "–"} · generation ${r.generation_ms ?? "–"} · total ${r.total_ms ?? "–"}`}</Field>
            <Field label="Tokens">{`prompt ${r.prompt_tokens ?? "–"} · output ${r.output_tokens ?? "–"} · thinking ${r.thinking_tokens ?? "–"}`}</Field>
            <Field label="Settings">{`${r.generation_model} · ${r.embedding_model} · chunk ${r.chunk_size}/${r.overlap} · top_k ${r.top_k} · prompt ${r.prompt_version}`}</Field>
            <Field label="Index built">{r.index_built_at}</Field>
          </dl>
          <h3>Retrieved chunks</h3>
          <table>
            <thead><tr><th>Rank</th><th>Paper</th><th>Page</th><th>Score</th><th>Cited</th></tr></thead>
            <tbody>
              {r.chunks.map((c) => (
                <tr key={c.rank} className={c.cited ? "cited" : ""}>
                  <td>{c.rank}</td><td>{c.paper}</td><td>{c.page}</td>
                  <td>{fmt(c.score, 3)}</td><td>{c.cited ? "yes" : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h3>Prompt</h3>
          <pre>{r.prompt}</pre>
          <h3>Raw response</h3>
          <pre>{r.raw_response}</pre>
        </>
      )}</Loading>
    </div>
  );
}

function Runs() {
  const [status, setStatus] = useState("");
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(null);
  const params = new URLSearchParams();
  if (status) params.set("status", status);
  if (q) params.set("q", q);
  const s = useApi(`/api/runs?${params}`);
  if (open) return <RunDetail id={open} onBack={() => setOpen(null)} />;
  return (
    <div>
      <div className="filters">
        <select value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">All statuses</option>
          <option value="ok">ok</option>
          <option value="no_answer">no_answer</option>
          <option value="api_error">api_error</option>
        </select>
        <input placeholder="Search questions" value={q} onChange={(e) => setQ(e.target.value)} />
      </div>
      <Loading state={s}>{(runs) => runs.length === 0 ? <p className="muted">No runs match.</p> : (
        <table>
          <thead><tr><th>Time</th><th>Question</th><th>Status</th><th>Answerable</th><th>ms</th><th>Tokens</th></tr></thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.run_id} className="click" onClick={() => setOpen(r.run_id)}>
                <td>{when(r.created_at)}</td><td>{r.question}</td>
                <td className={r.status}>{r.status}</td>
                <td>{r.answerable == null ? "–" : r.answerable ? "yes" : "no"}</td>
                <td>{r.total_ms ?? "–"}</td>
                <td>{(r.prompt_tokens ?? 0) + (r.output_tokens ?? 0) || "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}</Loading>
    </div>
  );
}

function EvalDetail({ id, onBack }) {
  const s = useApi(`/api/evals/${id}`);
  return (
    <div>
      <button onClick={onBack}>← Evals</button>
      <Loading state={s}>{(e) => (
        <>
          <h2>Eval {e.eval_id.slice(0, 8)}</h2>
          <p>{`${e.embedding_model} · chunk ${e.chunk_size}/${e.overlap} · ${e.n_questions} questions`}</p>
          <table>
            <thead><tr><th>Question</th><th>Type</th><th>First hit rank</th></tr></thead>
            <tbody>
              {e.results.map((r) => (
                <tr key={r.question_id} className={r.rank == null ? "miss" : ""}>
                  <td>{r.question_id}</td><td>{r.question_type}</td>
                  <td>{r.rank ?? "miss"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}</Loading>
    </div>
  );
}

function Evals() {
  const [open, setOpen] = useState(null);
  const s = useApi("/api/evals");
  if (open) return <EvalDetail id={open} onBack={() => setOpen(null)} />;
  return (
    <Loading state={s}>{(evals) => evals.length === 0 ? <p className="muted">No evals yet. Run python -m evaluation.evaluate.</p> : (
      <table>
        <thead><tr><th>Time</th><th>Chunk/overlap</th><th>Model</th><th>R@1</th><th>R@3</th><th>R@5</th><th>R@10</th><th>MRR</th></tr></thead>
        <tbody>
          {evals.map((e) => (
            <tr key={e.eval_id} className="click" onClick={() => setOpen(e.eval_id)}>
              <td>{when(e.created_at)}</td><td>{e.chunk_size}/{e.overlap}</td><td>{e.embedding_model}</td>
              <td>{fmt(e.recall_at_1)}</td><td>{fmt(e.recall_at_3)}</td><td>{fmt(e.recall_at_5)}</td>
              <td>{fmt(e.recall_at_10)}</td><td>{fmt(e.mrr)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    )}</Loading>
  );
}

export default function App() {
  const [tab, setTab] = useState("runs");
  return (
    <main>
      <h1>Audit viewer</h1>
      <Summary />
      <nav>
        <button className={tab === "runs" ? "on" : ""} onClick={() => setTab("runs")}>Runs</button>
        <button className={tab === "evals" ? "on" : ""} onClick={() => setTab("evals")}>Evals</button>
      </nav>
      {tab === "runs" ? <Runs /> : <Evals />}
    </main>
  );
}
