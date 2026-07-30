"use client";

import { FormEvent, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type Finding = { type: string; severity: string; message: string };
type Run = {
  name: string;
  status: "healthy" | "warning" | "failed";
  columns: { step: string; train_loss?: string | null; val_loss?: string | null; primary_metric?: string | null };
  summary: {
    rows: number;
    best_step?: number | null;
    best_value?: number | null;
    overfitting_score: number;
    instability_score: number;
    convergence: { state: string; estimated_remaining_steps?: number | null };
  };
  findings: Finding[];
  suggestions: string[];
  explanation: string;
  series: Record<string, number | null>[];
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export default function Home() {
  const [files, setFiles] = useState<File[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selectedName, setSelectedName] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const selected = useMemo(
    () => runs.find((run) => run.name === selectedName) ?? runs[0],
    [runs, selectedName],
  );

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!files.length) return;
    setLoading(true);
    setError("");
    const body = new FormData();
    files.forEach((file) => body.append("files", file));
    try {
      const response = await fetch(`${API_URL}/api/analyze`, { method: "POST", body });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail ?? "Analysis failed");
      setRuns(payload.runs);
      setSelectedName(payload.runs[0]?.name ?? "");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Analysis failed");
    } finally {
      setLoading(false);
    }
  }

  const chartKeys = selected
    ? [selected.columns.train_loss, selected.columns.val_loss, selected.columns.primary_metric].filter(Boolean) as string[]
    : [];

  return (
    <main>
      <section className="hero">
        <p className="eyebrow">OPEN-SOURCE ML ANALYTICS</p>
        <h1>ML Run Doctor</h1>
        <p>Upload training logs. Diagnose overfitting, instability, divergence, and convergence—without manually inspecting every chart.</p>
      </section>

      <form className="upload" onSubmit={submit}>
        <input
          type="file"
          accept=".csv,text/csv"
          multiple
          onChange={(event) => setFiles(Array.from(event.target.files ?? []))}
        />
        <button disabled={!files.length || loading}>{loading ? "Analyzing…" : "Analyze runs"}</button>
        <span>{files.length ? `${files.length} file(s) selected` : "Choose one or more CSV logs"}</span>
      </form>

      {error && <div className="error">{error}</div>}

      {runs.length > 0 && (
        <>
          <section className="grid summary-grid">
            {runs.map((run) => (
              <button
                key={run.name}
                className={`run-card ${run.status} ${selected?.name === run.name ? "selected" : ""}`}
                onClick={() => setSelectedName(run.name)}
              >
                <strong>{run.name}</strong>
                <span className="status">{run.status}</span>
                <small>Overfit: {Math.round(run.summary.overfitting_score * 100)}%</small>
                <small>Instability: {Math.round(run.summary.instability_score * 100)}%</small>
              </button>
            ))}
          </section>

          {selected && (
            <>
              <section className="panel question">
                <p className="eyebrow">WHY DID THIS RUN FAIL?</p>
                <h2>{selected.explanation}</h2>
                <div className="facts">
                  <span>Best step: {selected.summary.best_step ?? "n/a"}</span>
                  <span>Best value: {selected.summary.best_value?.toFixed(4) ?? "n/a"}</span>
                  <span>Convergence: {selected.summary.convergence.state}</span>
                </div>
              </section>

              <section className="panel chart-panel">
                <h2>Training curves</h2>
                <div className="chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={selected.series}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="step" />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      {chartKeys.map((key) => (
                        <Line key={key} type="monotone" dataKey={key} dot={false} strokeWidth={2} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="grid details-grid">
                <article className="panel">
                  <h2>Detected issues</h2>
                  {selected.findings.map((finding, index) => (
                    <div className="finding" key={`${finding.type}-${index}`}>
                      <strong>{finding.type}</strong>
                      <p>{finding.message}</p>
                    </div>
                  ))}
                </article>
                <article className="panel">
                  <h2>Recommended changes</h2>
                  <ol>
                    {selected.suggestions.map((suggestion) => <li key={suggestion}>{suggestion}</li>)}
                  </ol>
                </article>
              </section>
            </>
          )}
        </>
      )}

      {!runs.length && (
        <section className="empty panel">
          <h2>Start with a real training log</h2>
          <p>The MVP intentionally prioritizes the core product loop over PostgreSQL, Qdrant, Kubernetes, and observability infrastructure.</p>
        </section>
      )}
    </main>
  );
}
