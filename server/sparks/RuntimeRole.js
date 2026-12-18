// RuntimeRole.js — display role derived from the spark's ACTUAL serving state
// (estate-only layer, not upstream).
//
// Owner rule: sparkDash shows a node as "independent" (standalone) whenever it
// is live-serving its OWN engine on its own ports, even if the registry still
// carries a stale `role: "worker"` / `workerHeadId` entry from a previous paired
// (TP2/estate) mode. Registry config is NEVER rewritten — this is display truth
// computed per snapshot, so a stale worker entry can't mask a genuinely
// independent serving node, and the config stays authoritative for POLICY
// (polling gates, paired-worker probes, resident-model discovery).
//
// Regression guards (a genuinely-paired worker stays "worker"):
//   - its own LLM port does NOT answer (idle worker: nothing serving) → worker;
//   - its port answers with the SAME model id as its configured head (paired
//     serving of the head's engine family — TP2-style mirror) → worker.
// Fail-closed everywhere: unknown/blank evidence yields null = config role.

/**
 * @param {{role?: string|null, workerNode?: boolean|null, id?: string, workerHeadId?: string|null}} spark
 * @param {{ownLlm?: {available?: boolean, modelId?: string|null}|null,
 *          headModelId?: string|null}} state
 * @returns {{role: "standalone", configuredRole: string, roleSource:
 *            "runtime-serving", runtimeIndependent: true} | null}
 *   null when the configured role should be displayed unchanged.
 */
export function deriveRuntimeRole(spark, state = {}) {
  const configuredRole = spark?.role || (spark?.workerNode ? "worker" : "standalone");
  if (!spark || configuredRole !== "worker") return null;

  // Only paired workers can be stale-worker mislabels; an entry with no head
  // pairing is configured knowledge, not registry rot.
  const headId = typeof spark.workerHeadId === "string" ? spark.workerHeadId.trim() : "";
  if (!headId || headId === spark.id) return null;

  // Runtime evidence: the spark's OWN port answers with a served model.
  const ownLlm = state?.ownLlm ?? null;
  if (!ownLlm || ownLlm.available !== true) return null;
  const ownModel = typeof ownLlm.modelId === "string" ? ownLlm.modelId.trim() : "";
  if (!ownModel) return null;

  // Same-model paired serving is NOT independence (TP2-style mirror).
  const headModel = typeof state?.headModelId === "string" ? state.headModelId.trim() : "";
  if (headModel && headModel === ownModel) return null;

  return {
    role: "standalone",
    configuredRole: "worker",
    roleSource: "runtime-serving",
    runtimeIndependent: true,
  };
}
