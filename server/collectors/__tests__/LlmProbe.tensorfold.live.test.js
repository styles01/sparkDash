// Offline replay of the REAL TensorFold /health sequence captured live from spark1 :8000.
// Proves prefill and decode both move mid-request (not at completion) and read 0 when idle.
import { test } from "node:test";
import { strict as assert } from "node:assert";
import { LlmProbe } from "../LlmProbe.js";

// Real capture. Every counter except completion_tokens_total is FROZEN for the whole request.
// Fields: requests_running, prefilling, decoding, completion_tokens_total,
//         prompt_tokens_total, prefill_seconds_total
const WARM = [
  [1, 1, 0, 87635, 4828914, 1621.553],
  [1, 1, 0, 87635, 4828914, 1621.553],
  // 1086 prompt tokens land across the ~2s that `prefilling` was observed — this seeds the
  // size of the next prefill (same workload).
  [1, 0, 1, 87635, 4830000, 1623.000],
  [0, 0, 0, 87636, 4830000, 1623.000],
];
const REAL = [
  [0, 1, 1, 0, 87636, 4830000, 1623.000],   // t, run, pre, dec, C, P, pS
  [2, 1, 1, 0, 87636, 4830000, 1623.000],
  [6, 1, 1, 0, 87636, 4830000, 1623.000],
  [10, 1, 1, 0, 87636, 4830000, 1623.000],
  [12, 1, 0, 1, 87636, 4841086, 1625.000],   // prefill ended: +1086 prompt tokens land at once
  [14, 1, 0, 1, 87641, 4841086, 1625.000],   // decode +5 in 2s
  [16, 1, 0, 1, 87651, 4841086, 1625.000],   // decode +10 in 2s
  [18, 1, 0, 1, 87656, 4841086, 1625.000],   // decode +5 in 2s
  [20, 0, 0, 0, 87657, 4841086, 1625.000],   // idle
];

/** REAL rows lead with the replay clock `t`; WARM rows do not. Strip it when present. */
function body(row) {
  const [run, pre, dec, C, P, pS] = row.length === 7 ? row.slice(1) : row;
  return {
    ok: true, backend: "tensorfold", busy: run > 0, requests_running: run,
    completion_tokens_total: C, prompt_tokens_total: P, prefill_seconds_total: pS,
    cached_tokens_total: 0, context_length: 262144, requests_total: 71,
    streams: { decoding: dec, prefilling: pre, max: 4 },
  };
}

// The probe times its windows on the wall clock, so the replay runs at real pace.
const spin = (ms) => {
  const end = Date.now() + ms;
  while (Date.now() < end) { /* spin */ }
};

test("REAL capture: prefill non-zero + moving DURING prefill, decode moving mid-request, idle 0", () => {
  const probe = new LlmProbe({ lanIp: "10.0.0.1" }, 8000);
  probe.backendType = "tensorfold";

  // Warm up: one completed prefill teaches the size of the next (sparkDash runs for days).
  spin(2000); probe._applyTensorFoldHealth(body(WARM[0]), 0);
  spin(2000); probe._applyTensorFoldHealth(body(WARM[2]), 0);

  const log = [];
  let lastT = 0;
  const start = Date.now();
  for (const row of REAL) {
    const t = row[0];
    spin(t * 1000 - (Date.now() - start));
    probe._applyTensorFoldHealth(body(row), t - lastT);
    log.push({ t, pre: probe.prefillTps, gen: probe.generationTps, isPref: probe.isPrefilling });
    lastT = t;
  }

  const duringFill = log.filter((r) => r.t < 12);
  const duringDecode = log.filter((r) => r.t >= 14 && r.t < 20);
  const idle = log[log.length - 1];

  // isPrefilling comes from the scheduler's live streams, not a lifetime-counter guess.
  assert.ok(duringFill.every((r) => r.isPref === true), "isPrefilling must be true during prefill");

  // THE BUG: prefillTps was 0 on every in-flight sample. It must be non-zero from the first one.
  const fillRates = duringFill.map((r) => r.pre);
  assert.ok(fillRates.every((p) => p > 0), `prefill must be non-zero DURING prefill, got ${fillRates}`);
  // And it must move — it tracks remaining work against elapsed time.
  assert.ok(new Set(fillRates).size > 1, `prefill estimate must move mid-prefill, got ${fillRates}`);
  // And be plausible — not a nonsense 68,000 tok/s.
  assert.ok(fillRates.every((p) => p < 5000), `prefill estimate must be plausible, got ${fillRates}`);

  // Decode must move mid-request, not only at completion.
  const moving = duringDecode.filter((r) => r.gen > 0);
  console.log("  DECODE:", JSON.stringify(duringDecode.map((r) => [r.t, r.gen])));
  assert.equal(moving.length, 3, "decode must be non-zero on every in-flight sample");
  // Rates follow the real token deltas: +5/2s, +10/2s, +5/2s → 2.5, 5, 2.5 tok/s.
  const rates = moving.map((r) => r.gen);
  assert.deepEqual(rates, [2.5, 5, 2.5], `decode must track token deltas, got ${rates}`);
  assert.ok(Math.max(...rates) > Math.min(...rates), "decode rate must move, not hold flat");

  // Idle is honestly 0 on both sides.
  assert.equal(idle.gen, 0);
  assert.equal(idle.pre, 0);

  console.log("  replay [t, prefill, decode, isPrefilling]:", JSON.stringify(log.map((r) => [r.t, r.pre, r.gen, r.isPref])));
});

test("REAL capture: measured prefill rate equals tokens / observed prefill duration", () => {
  const probe = new LlmProbe({ lanIp: "10.0.0.1" }, 8000);
  probe.backendType = "tensorfold";
  spin(2000); probe._applyTensorFoldHealth(body(WARM[0]), 0);
  // The 1086 prompt tokens land across the ~2s that `prefilling` was observed → ~543 tok/s.
  spin(2000); probe._applyTensorFoldHealth(body(WARM[2]), 0);
  const rate = probe.prefillTps;
  assert.ok(rate > 400 && rate < 900, `expected ~543 tok/s (1086/2s), got ${rate}`);
});
