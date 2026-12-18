import { useEffect, useMemo, useRef, useState } from "react";

/**
 * LlmLivePage — who is calling the sparks, what they asked, what came back, how fast.
 *
 * Data comes from the attribution gateway (server/llmLogTap.js):
 *   GET /api/llm/requests   history
 *   WS  /ws/llm             live request records + engine log lines
 *
 * Standalone route: /live  (see constants.ts / useRoute.ts).
 */

type ReqRecord = {
  ts: number;
  rid: string;
  agent: string;
  profile: string;
  session: string;
  method: string;
  path: string;
  model: string;
  status: number;
  ms: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
};

function fmtTs(ts: number): string {
  const d = new Date(ts * 1000);
  return d.toTimeString().slice(0, 8);
}

function shortSession(s: string): string {
  if (!s) return "—";
  return s.length > 24 ? `${s.slice(0, 10)}…${s.slice(-6)}` : s;
}

export function LlmLivePage() {
  const [rows, setRows] = useState<ReqRecord[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [connected, setConnected] = useState(false);
  const [filter, setFilter] = useState("");
  const logBox = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    fetch("/api/llm/requests?limit=200")
      .then((r) => r.json())
      .then((d) => setRows(d.requests ?? []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/llm`);
    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "hello") setRows(msg.recent ?? []);
        else if (msg.type === "request") setRows((prev) => [...prev.slice(-499), msg.record]);
        else if (msg.type === "log") setLogs((prev) => [...prev.slice(-499), msg.line]);
      } catch { /* ignore malformed frame */ }
    };
    return () => ws.close();
  }, []);

  useEffect(() => {
    if (logBox.current) logBox.current.scrollTop = logBox.current.scrollHeight;
  }, [logs]);

  const visible = useMemo(() => {
    if (!filter.trim()) return rows;
    const f = filter.toLowerCase();
    return rows.filter((r) =>
      [r.agent, r.profile, r.session, r.model, r.path].some((v) => (v || "").toLowerCase().includes(f))
    );
  }, [rows, filter]);

  const totals = useMemo(() => {
    const by: Record<string, { agent: string; n: number; prompt: number; completion: number }> = {};
    for (const r of rows) {
      const a = r.agent || "anonymous";
      const t = (by[a] ||= { agent: a, n: 0, prompt: 0, completion: 0 });
      t.n += 1;
      t.prompt += r.prompt_tokens || 0;
      t.completion += r.completion_tokens || 0;
    }
    return Object.values(by).sort((x, y) => y.n - x.n);
  }, [rows]);

  return (
    <div style={{ padding: 16, fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace", fontSize: 13 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 12 }}>
        <strong style={{ fontSize: 16 }}>Live LLM traffic</strong>
        <span style={{ color: connected ? "#2e7d32" : "#c62828" }}>
          {connected ? "● connected" : "○ disconnected"}
        </span>
        <input
          placeholder="filter agent / session / model…"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          style={{ marginLeft: "auto", padding: "4px 8px", minWidth: 260 }}
        />
      </div>

      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
        {totals.map((t) => (
          <span key={t.agent} style={{ border: "1px solid #ddd", borderRadius: 6, padding: "2px 8px" }}>
            {t.agent} · {t.n} req · ↑{t.prompt} ↓{t.completion}
          </span>
        ))}
      </div>

      <table style={{ width: "100%", borderCollapse: "collapse", marginBottom: 16 }}>
        <thead>
          <tr style={{ textAlign: "left", borderBottom: "2px solid #ccc" }}>
            <th>time</th><th>agent</th><th>session</th><th>model</th><th>path</th>
            <th>status</th><th>ms</th><th>prompt</th><th>out</th>
          </tr>
        </thead>
        <tbody>
          {visible.slice().reverse().map((r) => (
            <tr key={r.rid} style={{ borderBottom: "1px solid #eee" }}>
              <td>{fmtTs(r.ts)}</td>
              <td style={{ fontWeight: 600 }}>{r.agent}</td>
              <td title={r.session}>{shortSession(r.session)}</td>
              <td>{r.model || "—"}</td>
              <td>{r.path}</td>
              <td style={{ color: r.status === 200 ? "#2e7d32" : "#c62828" }}>{r.status}</td>
              <td>{r.ms}</td>
              <td>{r.prompt_tokens ?? "—"}</td>
              <td>{r.completion_tokens ?? "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
        <strong>Engine log</strong>
        <span style={{ color: "#777" }}>(docker logs --follow)</span>
      </div>
      <div
        ref={logBox}
        style={{
          background: "#111", color: "#d0d0d0", padding: 10, height: 320,
          overflowY: "auto", borderRadius: 6, whiteSpace: "pre-wrap", fontSize: 12,
        }}
      >
        {logs.length === 0 ? "(no engine output yet)" : logs.join("\n")}
      </div>
    </div>
  );
}
