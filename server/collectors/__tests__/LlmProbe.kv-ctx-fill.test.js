/**
 * Estate kv fill (upstream-complementary, adopt decision 2026-12-17): the
 * nCtx-derived remainingCtx / nRemain / kvCacheTokensAvailable derivation in
 * _applyVllmMetrics must fill ONLY where upstream 2.91 leaves null. Upstream's
 * native reader _applyVllmKvPool owns kvCacheTokensAvailable when the usage
 * gauge + pool size exist; the estate derivation must never override it.
 * remainingCtx / nRemain are estate-only fields upstream never writes, so they
 * refresh every cycle from pool math (nRemain prefers the n_ctx denominator).
 */
import { test } from "node:test";
import { strict as assert } from "node:assert";
import { LlmProbe } from "../LlmProbe.js";

// cache_config_info pool 50000 tokens + 30% usage gauge: upstream's own fill path.
const UPSTREAM_KV = [
  'vllm:cache_config_info{model="m",engine="0",kv_cache_size_tokens="50000"} 1',
  'vllm:kv_cache_usage_perc{engine="0"} 0.3',
  "",
].join("\n");

const BARE = "vllm:num_requests_running{engine=\"0\"} 0\n";

function probe() {
  const p = new LlmProbe({ lanIp: "10.0.0.1" }, 8000);
  p.serverIsOpenAI = true;
  p.backendType = "vllm";
  p.authOpen = true;
  return p;
}

test("estate kv fill: upstream's own kvCacheTokensAvailable is never overridden", () => {
  const p = probe();
  // Previous poll's pool occupancy (the same values the live engine reports).
  p.kvUsedTokens = 3000;
  p.kvPoolTokens = 50000;
  p.contextLength = 262144;
  p._applyVllmMetrics(UPSTREAM_KV, 2);
  // Upstream's reader computes pool x (1 - usage) = 35000 from the gauge; the
  // estate derivation must leave that value untouched.
  assert.equal(p.kvCacheTokensAvailable, 35000, "estate fill must NOT override upstream");
  // Estate-only fields fill where upstream leaves null: pool minus used.
  assert.equal(p.remainingCtx, 47000);
  assert.equal(p.nRemain, 262144 - 3000);
});

test("estate kv fill: where upstream leaves kvCacheTokensAvailable null, the estate pool math fills it", () => {
  const p = probe();
  p.kvUsedTokens = 3000;
  p.kvPoolTokens = 50000;
  p.contextLength = 262144;
  p._applyVllmMetrics(BARE, 2);
  assert.notEqual(p.kvCacheTokensAvailable, null);
  assert.equal(p.kvCacheTokensAvailable, 47000);
  assert.equal(p.remainingCtx, 47000);
});

test("estate kv fill: nRemain falls back to the pool denominator when n_ctx is unknown", () => {
  const p = probe();
  p.kvUsedTokens = 3000;
  p.kvPoolTokens = 50000;
  p.nCtx = null;
  p.kvCacheTokensAvailable = null;
  p._applyVllmMetrics(BARE, 2);
  assert.equal(p.kvCacheTokensAvailable, 47000);
  assert.equal(p.remainingCtx, 47000);
  assert.equal(p.nRemain, p.remainingCtx);
});
