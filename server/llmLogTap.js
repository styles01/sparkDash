import { spawn } from "child_process";
import fs from "fs";
import http from "http";

/**
 * LLM request log tap — the sparkdash "who asked" pane.
 *
 * Source of truth: the attribution gateway's JSONL
 *   (/home/jaita/sparkgateway/requests.jsonl, one record per request).
 * Optional engine tail: docker logs --follow on the serving container.
 *
 * Mount:  mountLlmLog(app, { server })
 *   GET  /api/llm/requests?limit=200   -> recent typed records
 *   WS   /ws/llm                       -> live {type:"request"|"log"|"hello"}
 *
 * Read-only. Never mutates the gateway, the lane, or the log file.
 */

const REQ_LOG = process.env.SPARKDASH_LLM_REQ_LOG || "/app/gateway/requests.jsonl";
const MAX_IN_MEMORY = 500;

const recent = [];          // ring buffer of parsed request records
const clients = new Set();  // live ws clients

function seedFromDisk() {
  try {
    const raw = fs.readFileSync(REQ_LOG, "utf8");
    const lines = raw.trim().split("\n").slice(-MAX_IN_MEMORY);
    for (const line of lines) {
      try {
        recent.push(JSON.parse(line));
      } catch { /* skip a torn line */ }
    }
  } catch { /* no log yet — fine */ }
}

function broadcast(msg) {
  const payload = JSON.stringify(msg);
  for (const ws of clients) {
    try { ws.send(payload); } catch { /* closed */ }
  }
}

function pushRecord(rec) {
  recent.push(rec);
  if (recent.length > MAX_IN_MEMORY) recent.splice(0, recent.length - MAX_IN_MEMORY);
  broadcast({ type: "request", record: rec });
}

/** Tail the gateway log by byte offset. Rewrites (truncate) reset the offset. */
function tailRequestLog() {
  let offset = 0;
  try { offset = fs.statSync(REQ_LOG).size; } catch { /* not created yet */ }

  fs.watchFile(REQ_LOG, { interval: 500 }, (cur) => {
    if (!cur || !cur.size) return;
    if (cur.size < offset) offset = 0; // truncated/rotated
    if (cur.size === offset) return;
    try {
      const fd = fs.openSync(REQ_LOG, "r");
      const len = cur.size - offset;
      const buf = Buffer.alloc(len);
      fs.readSync(fd, buf, 0, len, offset);
      fs.closeSync(fd);
      offset = cur.size;
      for (const line of buf.toString("utf8").split("\n")) {
        const t = line.trim();
        if (!t) continue;
        try { pushRecord(JSON.parse(t)); } catch { /* torn line */ }
      }
    } catch { /* unreadable this tick */ }
  });
}

/**
 * The sparkDash container has no docker binary or socket, so the engine log is
 * relayed to a file by scripts/engine-log-relay.py on the host and read here
 * through the /app/gateway bind mount.
 */
const ENGINE_LOG = process.env.SPARKDASH_LLM_ENGINE_LOG || "/app/gateway/engine.log";

function tailEngineLogs() {
  let offset = 0;
  try { offset = fs.statSync(ENGINE_LOG).size; } catch { /* not created yet */ }

  fs.watchFile(ENGINE_LOG, { interval: 500 }, (cur) => {
    if (!cur || !cur.size) return;
    if (cur.size < offset) offset = 0; // rotated/truncated
    if (cur.size === offset) return;
    try {
      const fd = fs.openSync(ENGINE_LOG, "r");
      const len = cur.size - offset;
      const buf = Buffer.alloc(len);
      fs.readSync(fd, buf, 0, len, offset);
      fs.closeSync(fd);
      offset = cur.size;
      for (const line of buf.toString("utf8").split("\n")) {
        if (!line.trim()) continue;
        broadcast({ type: "log", line: line.slice(0, 2000) });
      }
    } catch { /* unreadable this tick */ }
  });
  return null;
}

export function mountLlmLog(app, { server } = {}) {
  seedFromDisk();
  tailRequestLog();
  tailEngineLogs();

  app.get("/api/llm/requests", (req, res) => {
    const limit = Math.min(Number(req.query.limit) || 200, MAX_IN_MEMORY);
    res.json({ ok: true, count: recent.length, requests: recent.slice(-limit) });
  });

  app.get("/api/llm/summary", (_req, res) => {
    const byAgent = {};
    for (const r of recent) {
      const a = r.agent || "anonymous";
      const s = (byAgent[a] ||= { agent: a, requests: 0, prompt: 0, completion: 0 });
      s.requests += 1;
      s.prompt += r.prompt_tokens || 0;
      s.completion += r.completion_tokens || 0;
    }
    res.json({ ok: true, agents: Object.values(byAgent).sort((x, y) => y.requests - x.requests) });
  });

  if (server) {
    // Lazy import so this module stays usable in tests without the ws server.
    import("ws").then(({ WebSocketServer }) => {
      // noServer + explicit routing: a second WebSocketServer bound to the same HTTP
      // server installs its own "upgrade" listener, and ws answers any path it does not
      // own with abortHandshake(socket, 400). On /ws that writes "400 Bad Request" into the
      // socket the main ws server just upgraded -> client sees RSV1, closes 1006, and the
      // dashboard shows "Live telemetry is disconnected". Handle only our own path.
      const wss = new WebSocketServer({ noServer: true });
      server.on("upgrade", (req, socket, head) => {
        const pathname = (req.url || "").split("?")[0];
        if (pathname !== "/ws/llm") return; // not ours: leave the socket alone
        wss.handleUpgrade(req, socket, head, (ws) => wss.emit("connection", ws, req));
      });
      wss.on("connection", (ws) => {
        clients.add(ws);
        try {
          ws.send(JSON.stringify({ type: "hello", recent: recent.slice(-100) }));
        } catch { /* closed immediately */ }
        ws.on("close", () => clients.delete(ws));
        ws.on("error", () => clients.delete(ws));
      });
      wss.on("error", (err) => console.error("[ws/llm] error:", err?.message));
    }).catch((err) => console.error("[ws/llm] unavailable:", err?.message));
  }

  console.log(`[llm-log] mounted — req log ${REQ_LOG}, engine log ${ENGINE_LOG}`);
}
