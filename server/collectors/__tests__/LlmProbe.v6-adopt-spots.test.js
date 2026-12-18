/**
 * ESTATE ADOPT SPOT-CHECK (adopt decision 2026-12-17, receipt
 * /home/jaita/trial-v2.91-work/suite-adopt.log): the estate v6 prefill
 * semantics, exercised against fixture counters captured READ-ONLY from the
 * live dsv41 lane at :8000 (vllm 0.31.1.dev0+g6e517b15.dsv41gb10, idle, TP2
 * spec k=6). Synth poll = +2000 uncached prompt tokens; no traffic is sent to
 * the lane. Routes verified:
 *   A. completed-window (the lane's real shape — it publishes all per-request
 *      prefill histograms): burst lands on its own denominator
 *      (computed / delta-prefill-time), uncached-only, held then decayed by
 *      the upstream #384 20s law.
 *   B. gauges-only live route (histograms stripped): burst on the iteration
 *      surplus, live at the forward, estate 5s hold while the request is
 *      live, then decay. Badge (isPrefilling) only during real prefill math;
 *      the occupancy fallback keeps prefillActive while a request is live.
 */
import { test, mock } from "node:test";
import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import { LlmProbe } from "../LlmProbe.js";

const RAW = readFileSync("/tmp/lane-metrics.txt", "utf8");
const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const line = (name) => new RegExp("^" + esc(name) + "\\{[^}]*\\} .+$", "gm");

function sub(txt, name, value) {
  const re = line(name);
  if (!re.test(txt)) throw new Error("missing metric " + name);
  return txt.replace(re, (m) => m.slice(0, m.lastIndexOf(" ") + 1) + value);
}
function strip(txt, name) {
  return txt.replace(line(name), (m) => "# " + m);
}

const P = "vllm:prompt_tokens_total";
const C = "vllm:prompt_tokens_cached_total";
const G = "vllm:generation_tokens_total";
const IT = "vllm:iteration_tokens_total_sum";
const RC = "vllm:request_prefill_time_seconds_count";
const RS = "vllm:request_prefill_time_seconds_sum";
const KV = "vllm:request_prefill_kv_computed_tokens_sum";
const RUN = "vllm:num_requests_running";

const baseIn = 8698306, baseOut = 379052, baseCached = 7688832;
const baseIter = 1388526, baseRC = 2587, baseKV = 917920;

function probeNow(clock) {
  const p = new LlmProbe({ lanIp: "127.0.0.1" }, 8000);
  p.serverIsOpenAI = true;
  p.backendType = "vllm";
  p.authOpen = true;
  p._tokenCountsSeeded = true;
  p.lastTokenCounts = { input: baseIn, output: baseOut, cached: baseCached };
  return p;
}

test("v6 completed-window burst: fires on its own denominator, uncached-only, #384 hold then decay", () => {
  // +2000 uncached prompt tokens, 2.0 s of recorded prefill compute (real histogram shape).
  let txt = sub(RAW, P, `${baseIn + 2000}.0`);
  txt = sub(txt, KV, `${baseKV + 2000}.0`);
  txt = sub(txt, RS, `${1139.5666178042156 + 2}.0`);
  txt = sub(txt, RC, `${baseRC + 1}.0`);

  const t0 = { now: 10_000 };
  mock.method(Date, "now", () => t0.now);
  const p = probeNow();
  p._lastPrefillTotals = { count: baseRC, time: 1139.5666178042156, kv: baseKV, cache: baseCached };

  p._applyVllmMetrics(txt, 2);
  // 2000 computed tokens / 2.0 s of prefill time = 1000 tok/s; nothing came
  // from the prefix cache this window, so cachedPrefillTps stays 0.
  assert.equal(p.prefillTps, 1000);
  assert.equal(p.uncachedPrefillTps, 1000);
  assert.equal(p.cachedPrefillTps, 0);
  assert.equal(p.isPrefilling, true);
  assert.equal(p.prefillActive, true);

  // Hold: identical counters 2 s and 6 s after the burst — upstream #384 law
  // holds the completed-window rate for 20 s instead of flashing to 0.
  t0.now += 2000;
  p._applyVllmMetrics(txt, 2);
  assert.equal(p.prefillTps, 1000);
  t0.now += 4000;
  p._applyVllmMetrics(txt, 2);
  assert.equal(p.prefillTps, 1000);

  // Decay: the hold expires after 20 s (never latches).
  t0.now += 19_000; // 25 s after the burst
  p._applyVllmMetrics(txt, 2);
  assert.equal(p.prefillTps, 0);
  assert.equal(p.uncachedPrefillTps, null);
  assert.equal(p.isPrefilling, false);
  assert.equal(p.prefillActive, false);
});

test("v6 uncached-only math: a 2000-token prefill with 1500 cache hits rates the 500 computed", () => {
  // The lane also reports the by-source split (the bySource refinement, which
  // owns cached/computed): advance it in step — local_cache_hit +1500,
  // local_compute +500.
  const BSH = 'vllm:prompt_tokens_by_source_total{engine="0",model_name="dsv41",source="';
  let txt = sub(RAW, P, `${baseIn + 2000}.0`);
  txt = sub(txt, C, `${baseCached + 1500}.0`);
  txt = txt.replace(
    new RegExp(BSH + 'local_cache_hit"\\} .+'),
    BSH + 'local_cache_hit"} ' + (7688832 + 1500) + ".0");
  txt = txt.replace(
    new RegExp(BSH + 'local_compute"\\} .+'),
    BSH + 'local_compute"} ' + (1009474 + 500) + ".0");
  txt = sub(txt, KV, `${baseKV + 500}.0`);
  txt = sub(txt, RS, `${1139.5666178042156 + 2}.0`);
  txt = sub(txt, RC, `${baseRC + 1}.0`);

  mock.method(Date, "now", () => 10_000);
  const p = probeNow();
  p._lastPrefillTotals = { count: baseRC, time: 1139.5666178042156, kv: baseKV, cache: baseCached };
  p._applyVllmMetrics(txt, 2);
  assert.equal(p.prefillTps, 250, "500 computed / 2 s");
  assert.equal(p.uncachedPrefillTps, 250);
  assert.equal(p.cachedPrefillTps, 750);
});
test("v6 gauges-only route: live iteration-surplus burst, estate 5s hold while live, then decay", () => {
  // Strip the per-request prefill histograms (build-without-them shape) and
  // put one live request on the engine.
  let txt = strip(RAW, RS);
  txt = strip(txt, RC);
  txt = strip(txt, KV);
  txt = strip(txt, C);
  txt = sub(txt, RUN, "1.0");
  // The synthetic 2k prefill: prompt AND the iteration counters advance ...
  const burst = sub(sub(txt, P, `${baseIn + 2000}.0`), IT, `${baseIter + 2000}.0`);

  const t0 = { now: 10_000 };
  mock.method(Date, "now", () => t0.now);
  const p = probeNow();
  p.lastTokenCounts.cached = null;
  p.lastIterSum = baseIter;
  p.lastTtftSum = 1310.2557072639465;
  p.lastTtftCount = 2588;

  p._applyVllmMetrics(burst, 2);
  // 2000 tokens (all uncached — cache counter absent) over the 2 s window.
  assert.equal(p.prefillTps, 1000);
  assert.equal(p.isPrefilling, true);
  assert.equal(p.prefillActive, true);

  // Estate 5s hold: the burst landed in one poll; the request is still live.
  t0.now += 2000;
  p._applyVllmMetrics(burst, 2);
  assert.equal(p.prefillTps, 1000, "held inside the 5s window");
  t0.now += 2500; // 4.5 s after the burst
  p._applyVllmMetrics(burst, 2);
  assert.equal(p.prefillTps, 1000, "still inside the 5s hold");

  // Decay: past the hold the gauge clears; the request is still live so the
  // badge falls back to the occupancy composite (upstream law), but the
  // prefill figure and the "prefilling" state are gone.
  t0.now += 2500; // 7 s after the burst
  p._applyVllmMetrics(burst, 2);
  assert.equal(p.prefillTps, 0);
  assert.equal(p.isPrefilling, false);
  assert.equal(p.prefillActive, true, "occupied request keeps the badge via the occupancy fallback");
});
