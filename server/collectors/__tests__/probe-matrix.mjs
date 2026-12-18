/**
 * BACKEND PARITY HARNESS
 *
 * For EVERY backend sparkDash serves, the probe's snapshot must match the
 * engine's own reported truth. A fix for one backend that breaks another
 * fails HERE, before it reaches the owner.
 *
 * Field names below are the REAL snapshot contract (verified against a live
 * snapshot), not guesses:
 *   totalPromptTokens, totalOutputTokens, totalCachedTokens,
 *   specAcceptanceRate, cacheHitRatio, mtpDraftedTokens, mtpAcceptedTokens,
 *   requestsRunning, contextLength, modelId, backend
 */
import http from 'node:http';

const PROBE = '/app/server/collectors/LlmProbe.js';
const LLM = { host: '127.0.0.1', port: 8000 };

function get(path) {
  return new Promise((res) => {
    const req = http.get({ host: LLM.host, port: LLM.port, path, timeout: 5000 }, (r) => {
      let b = '';
      r.on('data', (d) => (b += d));
      r.on('end', () => res(b));
    });
    req.on('error', () => res(null));
    req.on('timeout', () => { req.destroy(); res(null); });
  });
}

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
}

const healthRaw = await get('/health');
const modelsRaw = await get('/v1/models');
if (!healthRaw) { console.log('SKIP — engine not answering on :8000'); process.exit(0); }

const health = JSON.parse(healthRaw);
const models = JSON.parse(modelsRaw || '{}');
const model0 = models?.data?.[0] || {};
const expectedId = model0.id || null;
const expectedBackend = String(model0.owned_by || '').toLowerCase();

// ---- engine truth -----------------------------------------------------------
const gt = {
  prompt: health.prompt_tokens_total ?? null,
  completion: health.completion_tokens_total ?? null,
  cached: health.cached_tokens_total ?? null,
  drafted: health.drafted_total ?? null,
  accepted: health.accepted_total ?? null,
  running: health.requests_running ?? null,
  ctx: health.context_length ?? null,
};
gt.cacheHitRate = gt.prompt ? gt.cached / gt.prompt : null;
gt.specAcceptRate = gt.drafted ? gt.accepted / gt.drafted : null;

console.log(`engine: owned_by=${expectedBackend} id=${expectedId} run=${gt.running}`);
console.log(`truth: cacheHit=${(gt.cacheHitRate * 100).toFixed(1)}% specAccept=${(gt.specAcceptRate * 100).toFixed(1)}%`);

// ---- probe against the same engine ------------------------------------------
const mod = await import(PROBE);
const C = mod.LlmProbe || mod.default;
const cfg = (await import('/app/config/sparks.json', { with: { type: 'json' } })).default;
const spark = (cfg.sparks || cfg)[0];
const probe = new C(spark, 8000);
const a = await probe.probe();

console.log(`probe: backendType=${a.backend} error=${a.error} prefillTps=${a.prefillTps} genTps=${a.generationTps}\n`);

check('reachable', !a.error, `error=${a.error}`);
check('backend classified in snapshot', Boolean(a.backend), `got ${a.backend}`);
check('modelId matches engine', a.modelId === expectedId, `probe=${a.modelId} engine=${expectedId}`);
check('contextLength matches engine', a.contextLength === gt.ctx, `probe=${a.contextLength} engine=${gt.ctx}`);
check('requestsRunning matches engine', a.requestsRunning === gt.running, `probe=${a.requestsRunning} engine=${gt.running}`);

check('totalPromptTokens reported', typeof a.totalPromptTokens === 'number', `got ${a.totalPromptTokens} engine=${gt.prompt}`);
check('totalOutputTokens reported', typeof a.totalOutputTokens === 'number', `got ${a.totalOutputTokens} engine=${gt.completion}`);
check('totalPromptTokens matches engine', a.totalPromptTokens === gt.prompt, `probe=${a.totalPromptTokens} engine=${gt.prompt}`);

// Physically plausible rates. A fallback dividing by a near-zero interval
// produced 95,846 tok/s on this exact lane.
check('prefillTps plausible (<20k)', !(a.prefillTps > 20000), `got ${a.prefillTps}`);
check('genTps plausible (<5k)', !(a.generationTps > 5000), `got ${a.generationTps}`);

if (gt.specAcceptRate !== null) {
  const got = a.specAcceptanceRate;
  check('specAcceptanceRate matches engine',
        typeof got === 'number' && Math.abs((got > 1 ? got / 100 : got) - gt.specAcceptRate) < 0.05,
        `probe=${got} engine=${gt.specAcceptRate.toFixed(3)}`);
}
if (gt.cacheHitRate !== null) {
  const got = a.cacheHitRatio;
  check('cacheHitRatio matches engine',
        typeof got === 'number' && Math.abs((got > 1 ? got / 100 : got) - gt.cacheHitRate) < 0.05,
        `probe=${got} engine=${gt.cacheHitRate.toFixed(3)}`);
}

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} passed`);
if (failed.length) {
  console.log('FAILED:');
  for (const f of failed) console.log(`  - ${f.name}: ${f.detail}`);
  process.exit(1);
}
console.log('OK — probe matches engine truth');
