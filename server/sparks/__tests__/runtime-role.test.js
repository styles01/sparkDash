import test from "node:test";
import assert from "node:assert/strict";
import { SparkMonitor } from "../SparkMonitor.js";
import { deriveRuntimeRole } from "../RuntimeRole.js";

// Real instances, never started (no timers / no I/O in constructors).
// Metrics are injected to simulate probe results — same pattern as
// worker-derived-label.test.js / llm-moved-to-worker.test.js.
const head = (id = "h") => {
  const m = new SparkMonitor({ id, name: id, kind: "spark", role: "head", lanIp: "10.0.0.1" });
  m.online = true;
  return m;
};

const worker = (partial = {}, options = {}) =>
  new SparkMonitor(
    {
      id: "w",
      name: "w",
      kind: "spark",
      role: "worker",
      lanIp: "10.0.0.2",
      workerHeadId: "h",
      workerLabel: null,
      ...partial,
    },
    options,
  );

const withHead = (workerMon, headMon) => {
  workerMon._resolveHeadModelId = (headId) =>
    headId === headMon.spark.id ? headMon.headLlmModelId() : null;
  // Fresh worker-side state: the worker's OWN port (not the head's) answers
  // with an engine. This is what real monitors see for llmMonitoring:true.
  workerMon._metrics.llm = [{ available: true, modelId: workerMon._ownModel ?? "medgemma-2" }];
  return workerMon;
};

const ownModel = (workerMon, model) => {
  workerMon.spark._ownModel = model;
  workerMon._metrics.llm = [model ? { available: true, modelId: model } : { available: false, modelId: null }];
  return workerMon;
};

// ─── Independent serving beats a stale worker entry ──────────────────────────

test("stale worker entry: own live engine (no head model) displays as independent", () => {
  const h = head();
  h._metrics.llm = [{ modelId: null, available: false }]; // head serves nothing
  const w = withHead(worker(), h);
  ownModel(w, "medgemma-2");
  const snap = w.snapshot();
  assert.equal(snap.role, "standalone"); // displayed independent
  assert.equal(snap.configuredRole, "worker");
  assert.equal(snap.roleSource, "runtime-serving");
  assert.equal(snap.runtimeIndependent, true);
  // Registry config is untouched (display-only derivation).
  assert.equal(w.spark.role, "worker");
  assert.equal(w.spark.workerHeadId, "h");
});

test("stale worker entry: own engine differing from the head's model is independent", () => {
  const h = head();
  h._metrics.llm = [{ available: true, modelId: "dsv-something-tiny" }];
  const w = withHead(worker(), h);
  ownModel(w, "medgemma-2");
  const snap = w.snapshot();
  assert.equal(snap.role, "standalone");
  assert.equal(snap.runtimeIndependent, true);
});

// ─── Regression guards: genuine workers keep "worker" ────────────────────────

test("idle worker (own port does not answer) stays worker", () => {
  const h = head();
  h._metrics.llm = [{ available: true, modelId: "glm-x" }];
  const w = withHead(worker(), h);
  ownModel(w, null); // nothing serving on the worker's own port
  const snap = w.snapshot();
  assert.equal(snap.role, "worker");
  assert.equal(snap.runtimeIndependent, undefined);
  assert.equal(snap.configuredRole, undefined);
});

test("paired serving of the head's engine (same model) stays worker", () => {
  const h = head();
  h._metrics.llm = [{ available: true, modelId: "glm-x" }];
  const w = withHead(worker(), h);
  ownModel(w, "glm-x");
  const snap = w.snapshot();
  assert.equal(snap.role, "worker");
  assert.equal(snap.configuredRole, undefined);
});

test("no workerHeadId → config owns truth, never overridden", () => {
  const w = new SparkMonitor({ id: "w", name: "w", kind: "spark", role: "worker", lanIp: "10.0.0.2" });
  w._metrics.llm = [{ available: true, modelId: "medgemma-2" }];
  const snap = w.snapshot();
  assert.equal(snap.role, "worker");
  assert.equal(snap.runtimeIndependent, undefined);
});

test("self workerHeadId → never overridden", () => {
  const w = withHead(worker({ id: "h", workerHeadId: "h" }), head());
  ownModel(w, "medgemma-2");
  assert.equal(w.snapshot().role, "worker");
});

test("head resolver hiccup: unknown head + own live engine still derives independent", () => {
  const h = head();
  const w = withHead(worker(), h);
  ownModel(w, "medgemma-2");
  w._resolveHeadModelId = () => {
    throw new Error("registry hiccup");
  };
  const snap = w.snapshot();
  assert.equal(snap.role, "standalone");
  assert.equal(snap.runtimeIndependent, true);
});

test("standalone configured and serving: no override, no runtime fields", () => {
  const s = new SparkMonitor({ id: "s", name: "s", kind: "spark", role: "standalone", lanIp: "10.0.0.3" });
  s._metrics.llm = [{ available: true, modelId: "medgemma-2" }];
  const snap = s.snapshot();
  assert.equal(snap.role, "standalone");
  assert.equal(snap.configuredRole, undefined);
  assert.equal(snap.roleSource, undefined);
});

// ─── Derivation follows runtime state both ways ───────────────────────────────

test("derivation reverts to worker the moment the own engine stops answering", () => {
  const h = head();
  const w = withHead(worker(), h);
  ownModel(w, "medgemma-2");
  assert.equal(w.snapshot().role, "standalone");
  ownModel(w, null); // engine goes away → config role again (fail-closed)
  assert.equal(w.snapshot().role, "worker");
});

test("blank/evidence-less probes never flip the role", () => {
  const h = head();
  const w = withHead(worker(), h);
  w._metrics.llm = [{ available: true, modelId: "   " }];
  assert.equal(w.snapshot().role, "worker");
  w._metrics.llm = [{ available: true, modelId: null }];
  assert.equal(w.snapshot().role, "worker");
  w._metrics.llm = [];
  assert.equal(w.snapshot().role, "worker");
  w._metrics.llm = "garbage";
  assert.equal(w.snapshot().role, "worker");
});

// ─── Pure unit coverage ───────────────────────────────────────────────────────

test("deriveRuntimeRole: unit-level contract", () => {
  const spark = { role: "worker", workerNode: true, id: "w", workerHeadId: "h" };
  assert.deepEqual(
    deriveRuntimeRole(spark, { ownLlm: { available: true, modelId: "medgemma-2" }, headModelId: null }),
    deriveRuntimeRole(spark, { ownLlm: { available: true, modelId: "medgemma-2" }, headModelId: undefined }),
  );
  assert.deepEqual(
    deriveRuntimeRole(spark, { ownLlm: { available: true, modelId: "medgemma-2" }, headModelId: null }),
    { role: "standalone", configuredRole: "worker", roleSource: "runtime-serving", runtimeIndependent: true },
  );
  assert.equal(deriveRuntimeRole(spark, { ownLlm: { available: true, modelId: "same" }, headModelId: "same" }), null);
  assert.equal(deriveRuntimeRole(spark, { ownLlm: { available: false, modelId: "x" }, headModelId: null }), null);
  assert.equal(deriveRuntimeRole({ role: "standalone" }, { ownLlm: { available: true, modelId: "x" } }), null);
  assert.equal(deriveRuntimeRole(null, {}), null);
});
