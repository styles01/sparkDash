// EstateMode.js — estate spark-role truth (estate-only layer, not upstream).
//
// /home/jaita/sparkDash/config/estate-mode.json is published by the estate flip
// scripts (~/launchers/estate-publish-role.sh — called from switch-estate.sh and
// from every per-lane canonical launcher). The server reads it ON REQUEST with a
// 5s cache and merges `{estateRole, estateMode}` into each spark payload, plus
// the card-header label the PREBUILT dist already renders (workerLabel ||
// workerDerivedLabel) — server-side only, NO UI rebuild.
//
// Merge behavior on failure is fail-open and label-neutral: a missing, corrupt
// or stale file yields null estate fields and never clobbers the normal
// workerDerivedLabel (head model mirror).

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
// This module lives in server/sparks/, so the config dir is TWO levels up
// (same layout as server/config.js's ROOT = server/..).
const DEFAULT_PATH = path.resolve(__dirname, "..", "..", "config", "estate-mode.json");
const TTL_MS = 5000;

let cache = { data: null, mtimeMs: null, at: 0 };

/** Reset only the reader cache (test hook). Never touches the file. */
export function resetEstateModeCacheForTest() {
  cache = { data: null, mtimeMs: null, at: 0 };
}

/** File path override for tests: ESTATE_MODE_JSON_PATH, else <server>/../config. */
export function estateModePath() {
  return process.env.ESTATE_MODE_JSON_PATH || DEFAULT_PATH;
}

/**
 * Read the published estate truth. Returns
 *   {mode, roles: {spark1, spark2}, engines: {...}, updated_utc}
 * or null when the file is missing/invalid. Cached for TTL_MS; a file mtime
 * change invalidates the cache immediately even inside the window.
 * @param {number} [now] epoch ms, injectable for tests
 */
export function readEstateMode(now = Date.now()) {
  const file = estateModePath();
  let stat = null;
  try {
    stat = fs.statSync(file);
  } catch {
    cache = { data: null, mtimeMs: null, at: now };
    return null;
  }
  if (now - cache.at < TTL_MS && stat.mtimeMs === cache.mtimeMs) {
    return cache.data; // fresh window + unchanged file
  }
  let data = null;
  try {
    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    if (raw && typeof raw === "object" && (raw.mode || raw.roles)) {
      data = raw;
    }
  } catch {
    data = null; // corrupt write never wedges the payload
  }
  cache = { data, mtimeMs: stat.mtimeMs, at: now };
  return data;
}

/**
 * Map a spark (config or snapshot shape) to its estate node key
 * "spark1" | "spark2" | null. Estate layout: spark-001 = head/text lane node,
 * spark-002 = the TP2 worker / media / free node (known ids + ssh/lan targets).
 * @param {{id?: string, lanIp?: string, ssh?: {host?: string}, role?: string, workerNode?: boolean, isLocal?: boolean}} spark
 * @returns {string | null}
 */
export function estateNodeKey(spark) {
  if (!spark) return null;
  const id = String(spark.id || "");
  if (id === "spark-001" || id === "larry-spark-2") {
    return id === "larry-spark-2" ? "spark2" : "spark1";
  }
  const hay = `${id} ${spark.lanIp || ""} ${spark.ssh?.host || ""}`;
  if (/spark[-_.]?2/i.test(id)) return "spark2";
  if (/spark[-_.]?1/i.test(id)) return "spark1";
  if (/10\.200\.0\.2/.test(hay) || /192\.168\.2\.50/.test(hay)) return "spark2";
  if (spark.role === "worker" || spark.workerNode === true) return "spark2";
  if (spark.isLocal) return "spark1";
  return null;
}

/**
 * Merge the estate truth into a spark payload. Returns a COPY — registry
 * config and the workerLabel override contract are untouched (display-only,
 * same law as workerDerivedLabel). Only the worker-role spark's derived label
 * is overridden by the estate role; a manual workerLabel still wins in the
 * frontend, and no estate file means no change at all.
 * @template T
 * @param {T & {role?: string, workerNode?: boolean, workerDerivedLabel?: string|null}} spark
 * @param {ReturnType<typeof readEstateMode>} [estate]
 * @returns {T & {estateRole: string|null, estateMode: string|null}}
 */
export function applyEstateMode(spark, estate = readEstateMode()) {
  const node = estateNodeKey(spark);
  const role = estate?.roles?.[node] ?? null;
  const mode = estate?.mode ?? null;
  const out = { ...spark, estateRole: role, estateMode: mode };
  if (
    role &&
    node === "spark2" &&
    (out.role === "worker" || out.workerNode === true)
  ) {
    out.workerDerivedLabel = role;
  }
  return out;
}
