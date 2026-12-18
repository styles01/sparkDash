import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import {
  applyEstateMode,
  estateNodeKey,
  readEstateMode,
  resetEstateModeCacheForTest,
} from "../EstateMode.js";
import { SparkMonitor } from "../SparkMonitor.js";

// ─── test harness ─────────────────────────────────────────
// The publish helper is an estate script on the box; the suite runs on the
// host next to it. Skip (never fail) when the box layout is not present
// (e.g. a container CI run that cannot see /home/jaita/launchers).
const PUBLISH_SCRIPT =
  process.env.ESTATE_PUBLISH_SCRIPT || "/home/jaita/launchers/estate-publish-role.sh";
const publishAvailable = () => fs.existsSync(PUBLISH_SCRIPT);

const tmpDir = () => fs.mkdtempSync(path.join(os.tmpdir(), "estate-mode-"));
const estateFile = (dir) => path.join(dir, "estate-mode.json");

const publish = (args, file) =>
  execFileSync(PUBLISH_SCRIPT, args, {
    env: { ...process.env, ESTATE_MODE_FILE: file },
    encoding: "utf8",
  });

const writeEstateFile = (file, obj) =>
  fs.writeFileSync(file, JSON.stringify(obj, null, 2) + "\n");

const workerSpark = () => ({
  id: "larry-spark-2",
  name: "Larry Spark 2",
  role: "worker",
  workerNode: true,
  workerLabel: null,
  workerDerivedLabel: "dsv41",
  ssh: { host: "10.200.0.2" },
});

const headSpark = () => ({
  id: "spark-001",
  name: "Larry Spark",
  role: "standalone",
  workerNode: false,
  isLocal: true,
});

// ─── node-key mapping ─────────────────────────────────────
test("estateNodeKey maps the estate ids/targets to spark1/spark2", () => {
  assert.equal(estateNodeKey(headSpark()), "spark1");
  assert.equal(estateNodeKey(workerSpark()), "spark2");
  // shape-flexible: registry spark configs and snapshots both resolve
  assert.equal(estateNodeKey({ id: "spark-002", lanIp: "192.168.2.50" }), "spark2");
  assert.equal(estateNodeKey({ id: "spark-002", ssh: { host: "10.200.0.2" } }), "spark2");
  assert.equal(estateNodeKey(null), null);
  assert.equal(estateNodeKey({ id: "nas-7" }), null);
});

// ─── reader: present / absent / corrupt / stale-cache ─────
test("readEstateMode parses a present truth file", () => {
  const dir = tmpDir();
  const truth = {
    mode: "dsv41",
    roles: { spark1: "TP2 head (dsv41)", spark2: "TP2 worker" },
    engines: { spark1: "dsv41-serve:v6-ablitp" },
    updated_utc: "2026-12-18T00:00:00Z",
  };
  const file = estateFile(dir);
  writeEstateFile(file, truth);
  process.env.ESTATE_MODE_JSON_PATH = file;
  try {
    resetEstateModeCacheForTest();
    assert.deepEqual(readEstateMode(1000), truth);
  } finally {
    delete process.env.ESTATE_MODE_JSON_PATH;
    resetEstateModeCacheForTest();
  }
});

test("readEstateMode returns null for an absent file and never merges", () => {
  const dir = tmpDir();
  const missing = estateFile(path.join(dir, "nope"));
  process.env.ESTATE_MODE_JSON_PATH = path.join(missing, "x.json");
  try {
    resetEstateModeCacheForTest();
    // Missing/invalid → null truth: fields go null and NO derived-label override.
    const merged = applyEstateMode(workerSpark(), readEstateMode());
    assert.equal(merged.estateRole, null);
    assert.equal(merged.estateMode, null);
    assert.equal(merged.workerDerivedLabel, "dsv41");
  } finally {
    delete process.env.ESTATE_MODE_JSON_PATH;
    resetEstateModeCacheForTest();
  }
});

test("readEstateMode tolerates a corrupt file (fail-open, no crash)", () => {
  const dir = tmpDir();
  const file = estateFile(dir);
  fs.writeFileSync(file, "{not json at all");
  process.env.ESTATE_MODE_JSON_PATH = file;
  try {
    resetEstateModeCacheForTest();
    assert.equal(readEstateMode(1000), null);
    const merged = applyEstateMode(workerSpark(), readEstateMode(1001));
    assert.equal(merged.estateRole, null);
    assert.equal(merged.workerDerivedLabel, "dsv41");
  } finally {
    delete process.env.ESTATE_MODE_JSON_PATH;
    resetEstateModeCacheForTest();
  }
});

test("readEstateMode caches within TTL and re-reads on mtime change or expiry", () => {
  const dir = tmpDir();
  const file = estateFile(dir);
  const first = { mode: "dsv41", roles: { spark2: "TP2 worker" }, updated_utc: "u1" };
  const second = { mode: "media", roles: { spark2: "media node" }, updated_utc: "u2" };
  writeEstateFile(file, first);
  process.env.ESTATE_MODE_JSON_PATH = file;
  try {
    resetEstateModeCacheForTest();
    const t0 = 1_000_000;
    // A fresh window + unchanged file serves the SAME cached object...
    const firstRead = readEstateMode(t0);
    assert.equal(firstRead.mode, "dsv41");
    assert.equal(readEstateMode(t0 + 1000), firstRead);
    // ...but a rewritten file (new mtime) re-reads immediately, even inside TTL.
    writeEstateFile(file, second);
    const refreshed = readEstateMode(t0 + 1000);
    assert.notEqual(refreshed, firstRead);
    assert.equal(refreshed.mode, "media");
    // And the TTL window alone (file untouched since) also re-reads: a stale
    // cache can never pin an old truth past 5s.
    const afterTtl = readEstateMode(t0 + 6000);
    assert.notEqual(afterTtl, refreshed);
    assert.equal(afterTtl.mode, "media");
  } finally {
    delete process.env.ESTATE_MODE_JSON_PATH;
    resetEstateModeCacheForTest();
  }
});

// ─── merge behavior ───────────────────────────────────────
test("applyEstateMode merges estateRole/estateMode and overrides the worker header label", () => {
  const estate = {
    mode: "dsv41",
    roles: { spark1: "TP2 head (dsv41)", spark2: "TP2 worker" },
    engines: {},
    updated_utc: "2026-12-18T00:00:00Z",
  };
  const worker = applyEstateMode(workerSpark(), estate);
  assert.equal(worker.estateRole, "TP2 worker");
  assert.equal(worker.estateMode, "dsv41");
  // Header badge path the prebuilt dist renders (workerLabel || workerDerivedLabel):
  assert.equal(worker.workerLabel, null);
  assert.equal(worker.workerDerivedLabel, "TP2 worker");
  // Display-only merge: the source object is untouched.
  assert.equal(workerSpark().workerDerivedLabel, "dsv41");
  assert.equal(workerSpark().estateRole, undefined);

  const head = applyEstateMode(headSpark(), estate);
  assert.equal(head.estateRole, "TP2 head (dsv41)");
  assert.equal(head.estateMode, "dsv41");
  // spark1 is not the worker card: header label machinery untouched.
  assert.equal(head.workerDerivedLabel, undefined);
});

test("applyEstateMode covers all published mode shapes", () => {
  const shapes = [
    { mode: "media", roles: { spark1: "qwen-fn text lane", spark2: "media node" } },
    { mode: "stopped", roles: { spark2: "free (independent)" } },
    { mode: "qwen4-35b", roles: { spark2: "free (independent)" } },
  ];
  for (const estate of shapes) {
    const merged = applyEstateMode(workerSpark(), estate);
    assert.equal(merged.estateMode, estate.mode);
    assert.equal(merged.estateRole, estate.roles.spark2);
    assert.equal(merged.workerDerivedLabel, estate.roles.spark2);
  }
});

// ─── live snapshot path (the prebuilt dist consumes this) ─
test("SparkMonitor.snapshot() carries estate fields on the worker card", async (t) => {
  const dir = tmpDir();
  const file = estateFile(dir);
  writeEstateFile(file, {
    mode: "dsv41",
    roles: { spark1: "TP2 head (dsv41)", spark2: "TP2 worker" },
    engines: { spark1: "dsv41-serve:v6-ablitp", spark2: "TP2 rank-1" },
    updated_utc: "2026-12-18T00:00:00Z",
  });
  process.env.ESTATE_MODE_JSON_PATH = file;
  t.after(() => {
    delete process.env.ESTATE_MODE_JSON_PATH;
    resetEstateModeCacheForTest();
  });
  resetEstateModeCacheForTest();

  const mon = new SparkMonitor(
    {
      id: "larry-spark-2",
      name: "Larry Spark 2",
      kind: "spark",
      role: "worker",
      workerNode: true,
      lanIp: "192.168.2.50",
      ssh: { host: "10.200.0.2" },
      workerHeadId: "spark-001",
      workerLabel: null,
    },
    { resolveHeadModelId: () => null },
  );
  mon.online = true;
  const snap = mon.snapshot();
  assert.equal(snap.estateRole, "TP2 worker");
  assert.equal(snap.estateMode, "dsv41");
  assert.equal(snap.workerDerivedLabel, "TP2 worker");
});

// ─── publish helper (box script): output shapes + idempotency ─
test("estate-publish-role.sh writes the truth shape atomically", { skip: !publishAvailable() }, () => {
  const dir = tmpDir();
  const file = estateFile(dir);
  const out = JSON.parse(publish(["dsv41", "TP2 head (dsv41)", "TP2 worker", '{"spark1":"dsv41-serve:v6-ablitp","spark2":"TP2 rank-1"}'], file));
  assert.equal(out.mode, "dsv41");
  assert.deepEqual(out.roles, { spark1: "TP2 head (dsv41)", spark2: "TP2 worker" });
  assert.deepEqual(out.engines, { spark1: "dsv41-serve:v6-ablitp", spark2: "TP2 rank-1" });
  assert.match(out.updated_utc, /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/);
  // On-disk file is the same shape (single atomic write, valid JSON).
  assert.deepEqual(JSON.parse(fs.readFileSync(file, "utf8")), out);
  // No leftover tmp files in the config dir.
  assert.deepEqual(fs.readdirSync(dir).filter((n) => n.includes(".tmp-")), []);
});

test("estate-publish-role.sh is idempotent and '-' preserves previous truth", { skip: !publishAvailable() }, () => {
  const dir = tmpDir();
  const file = estateFile(dir);
  publish(["dsv41", "TP2 head (dsv41)", "TP2 worker", "-"], file);
  const stat1 = fs.statSync(file);
  // Same truth again: no rewrite (mtime stands still).
  publish(["dsv41", "TP2 head (dsv41)", "TP2 worker", "-"], file);
  const stat2 = fs.statSync(file);
  assert.equal(stat2.mtimeMs, stat1.mtimeMs);
  // Mode change with "-" roles keeps the previous role truth (partial update).
  const out = JSON.parse(publish(["stopped", "-", "free (independent)", "-"], file));
  assert.equal(out.mode, "stopped");
  assert.equal(out.roles.spark1, "TP2 head (dsv41)");
  assert.equal(out.roles.spark2, "free (independent)");
  // Empty role string clears that node's role.
  const out2 = JSON.parse(publish(["media", "", "media node", '{"spark2":"TTS+image"}'], file));
  assert.equal(out2.roles.spark1, null);
  assert.equal(out2.roles.spark2, "media node");
  assert.deepEqual(out2.engines, { spark2: "TTS+image" });
});
