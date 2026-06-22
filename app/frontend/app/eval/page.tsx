"use client";

import { useEffect, useMemo, useState } from "react";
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
import { getLeaderboard, getPrompt, getRunConfig } from "../../lib/api";
import {
  ANSWER_CONFIG_KEYS,
  ANSWER_METRICS,
  RETRIEVAL_CONFIG_KEYS,
  RETRIEVAL_METRICS,
  type EvalKind,
  type LeaderboardRow,
} from "../../lib/types";

// Series colors drawn from the brand palette (tokens.css). Charts are one of the
// few sanctioned uses of the warm secondaries.
const COLORS = [
  "#B1134C", // rasp-600 (accent)
  "#F09B66", // warm-peach
  "#FFAC27", // warm-amber
  "#2E7D5B", // success green
  "#8E0F3D", // rasp-700
  "#C8285F", // rasp-500
];

const KINDS: { key: EvalKind; label: string }[] = [
  { key: "retrieval", label: "Retrieval" },
  { key: "answer", label: "Answer" },
];

function metricsFor(kind: EvalKind): readonly string[] {
  return kind === "retrieval" ? RETRIEVAL_METRICS : ANSWER_METRICS;
}
function configKeysFor(kind: EvalKind): readonly string[] {
  return kind === "retrieval" ? RETRIEVAL_CONFIG_KEYS : ANSWER_CONFIG_KEYS;
}

function fmtTime(iso: string): string {
  // ISO → "06-18 17:49"; fall back to the raw string if unparseable.
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

export default function EvalPage() {
  const [kind, setKind] = useState<EvalKind>("retrieval");
  const [rows, setRows] = useState<LeaderboardRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [selected, setSelected] = useState<string | null>(null);

  // lazy per-run detail
  const [configText, setConfigText] = useState<string | null>(null);
  const [promptText, setPromptText] = useState<string | null>(null);

  const metrics = metricsFor(kind);
  const configKeys = configKeysFor(kind);

  useEffect(() => {
    let live = true;
    setLoading(true);
    setError(null);
    setSelected(null);
    setHidden(new Set());
    getLeaderboard(kind)
      .then((data) => {
        if (!live) return;
        // oldest → newest, so the chart reads left-to-right in time
        const sorted = [...data].sort((a, b) =>
          (a.created_at ?? "").localeCompare(b.created_at ?? ""),
        );
        setRows(sorted);
      })
      .catch((e) => live && setError(String(e)))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
  }, [kind]);

  // Load config + prompt for the selected run.
  useEffect(() => {
    setConfigText(null);
    setPromptText(null);
    if (!selected) return;
    const row = rows.find((r) => r.run_id === selected);
    let live = true;
    getRunConfig(selected)
      .then((r) => live && setConfigText(r.config))
      .catch(() => live && setConfigText("(config snapshot not found)"));
    const hash = row?.prompt_hash;
    if (kind === "answer" && hash) {
      getPrompt(hash)
        .then((r) => live && setPromptText(r.text))
        .catch(() => live && setPromptText("(prompt not found for this run)"));
    }
    return () => {
      live = false;
    };
  }, [selected, kind, rows]);

  // Numeric chart data: one point per run, metric columns coerced to numbers.
  const chartData = useMemo(
    () =>
      rows.map((r) => {
        const point: Record<string, string | number | null> = {
          run_id: r.run_id,
          when: fmtTime(r.created_at ?? ""),
        };
        for (const m of metrics) {
          const v = parseFloat(r[m]);
          point[m] = Number.isNaN(v) ? null : v;
        }
        return point;
      }),
    [rows, metrics],
  );

  const selectedRow = selected ? rows.find((r) => r.run_id === selected) : null;

  function toggleMetric(m: string) {
    setHidden((prev) => {
      const next = new Set(prev);
      if (next.has(m)) next.delete(m);
      else next.add(m);
      return next;
    });
  }

  return (
    <div className="app">
      <div className="topbar">
        <div className="brand">
          <span className="logo">edgar</span>
          <span className="div">/</span>
          <span className="sub">Eval Monitoring</span>
        </div>
        <nav className="topnav">
          <a href="/">Chat</a>
          <a href="/eval/" className="active">Eval</a>
        </nav>
      </div>

      <div className="eval-wrap">
        <div className="eval-tabs">
          {KINDS.map((k) => (
            <button
              key={k.key}
              className={`eval-tab ${kind === k.key ? "active" : ""}`}
              onClick={() => setKind(k.key)}
            >
              {k.label}
            </button>
          ))}
        </div>

        {loading && <p className="eval-note">Loading…</p>}
        {error && <p className="eval-note eval-err">{error}</p>}
        {!loading && !error && rows.length === 0 && (
          <p className="eval-note">No {kind} runs recorded yet.</p>
        )}

        {!loading && !error && rows.length > 0 && (
          <>
            {/* ---- Metrics over time ---- */}
            <section className="ez-card eval-card">
              <div className="ez-label">Metrics over time</div>
              <div className="eval-chart">
                <ResponsiveContainer width="100%" height={340}>
                  <LineChart
                    data={chartData}
                    margin={{ top: 12, right: 20, bottom: 4, left: -8 }}
                    onClick={(s: { activeLabel?: string }) =>
                      s?.activeLabel && setSelected(String(s.activeLabel))
                    }
                  >
                    <CartesianGrid stroke="#EDEDED" vertical={false} />
                    <XAxis
                      dataKey="run_id"
                      tick={{ fontSize: 11, fill: "#6B6B6B" }}
                      stroke="#C4C4C4"
                    />
                    <YAxis tick={{ fontSize: 11, fill: "#6B6B6B" }} stroke="#C4C4C4" />
                    <Tooltip
                      contentStyle={{
                        fontSize: 12,
                        borderRadius: 10,
                        border: "1px solid #E0E0E0",
                      }}
                    />
                    <Legend
                      onClick={(e) => {
                        const dk = e?.dataKey;
                        if (typeof dk === "string") toggleMetric(dk);
                      }}
                      wrapperStyle={{ fontSize: 12, cursor: "pointer" }}
                    />
                    {metrics.map((m, i) => (
                      <Line
                        key={m}
                        type="monotone"
                        dataKey={m}
                        hide={hidden.has(m)}
                        stroke={COLORS[i % COLORS.length]}
                        strokeWidth={2}
                        connectNulls
                        dot={{ r: 3 }}
                        activeDot={{ r: 6 }}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <p className="eval-hint">
                Click a point (or a table row) to inspect that run’s config. Click a
                legend label to toggle a series.
              </p>
            </section>

            {/* ---- Leaderboard table ---- */}
            <section className="ez-card eval-card">
              <div className="ez-label">{kind} leaderboard</div>
              <div className="lb-scroll">
                <table className="lb-table">
                  <thead>
                    <tr>
                      <th>run_id</th>
                      <th>when</th>
                      {metrics.map((m) => (
                        <th key={m}>{m}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr
                        key={r.run_id}
                        className={selected === r.run_id ? "sel" : ""}
                        onClick={() => setSelected(r.run_id)}
                      >
                        <td className="mono">{r.run_id}</td>
                        <td>{fmtTime(r.created_at ?? "")}</td>
                        {metrics.map((m) => (
                          <td key={m} className="num">{r[m] ?? "—"}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {/* ---- Selected run config ---- */}
            {selectedRow && (
              <section className="ez-card eval-card">
                <div className="ez-label">
                  Config · <span className="mono">{selectedRow.run_id}</span>
                  {selectedRow.mock === "True" && <span className="ez-chip">mock</span>}
                </div>

                <div className="cfg-grid">
                  {configKeys.map((k) => (
                    <div className="cfg-item" key={k}>
                      <span className="cfg-k">{k}</span>
                      <span className="cfg-v mono">{selectedRow[k] || "—"}</span>
                    </div>
                  ))}
                </div>

                {kind === "answer" && (
                  <details className="cfg-block">
                    <summary>
                      Answer prompt
                      {selectedRow.prompt_hash
                        ? ` · ${selectedRow.prompt_hash}`
                        : " · (not recorded)"}
                    </summary>
                    <pre className="cfg-pre">
                      {promptText ?? "Loading…"}
                    </pre>
                  </details>
                )}

                <details className="cfg-block">
                  <summary>Full config.yaml snapshot</summary>
                  <pre className="cfg-pre">{configText ?? "Loading…"}</pre>
                </details>
              </section>
            )}
          </>
        )}
      </div>
    </div>
  );
}
