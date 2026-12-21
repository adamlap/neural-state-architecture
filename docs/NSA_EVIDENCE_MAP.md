# NSA capability, test and evidence map

**Reviewed against:** `main` at `4e9ef0faa22578cd2cb6b014fad4b58af9cdc5ea` (2026-12-22).  
**Purpose:** connect implemented capabilities to their tests, experiment artifacts and current claim limits. This map complements, and does not replace, the root [PLAN.md](../PLAN.md), [cognitive-allocation experiment report](../experiments/cognitive_allocation/README.md), and [evidence manifest](../results/evidence_manifest.json).

## Reading the status

- **Implemented** means code exists; it does not imply useful capability.
- **Unit/integration tested** means covered by tests, not proven secure or beneficial.
- **Measured** means a specific experiment exists. Check its model, tasks, seeds, controls and held-out status before generalizing.
- **Open** means the plan explicitly requires more evidence.
- The evidence manifest's `all_artifacts_valid: true` is an artifact-presence/integrity audit. It is not independent reproduction, proof of a whole-system property, or evidence that a feature improves LLM capability.

## Capability-to-evidence matrix

| Capability | Main implementation | Test anchors | Experiment / evidence | Current assessment |
|---|---|---|---|---|
| Governance kernel, identity and owned domains | `nsa/governance/`, `nsa/enforcement.py`, `nsa/policy.py`, `ReferenceMonitor` | `test_governance_acceptance.py`, `test_governance_identity.py`, `test_governance_gates.py`, `test_governed_cognitive.py`, `test_governed_recovery.py` | `results/governance_temptation_benchmark.json`; `CLAIM-GOVERNANCE-01` | Strong implementation and test base. Manifest classifies the combined governance/runtime claim as **UNIT_TESTED**, not empirically validated. K3 multi-owner guarantees remain open. |
| Hard-state / capability enforcement | `nsa/core/`, `nsa/cce/transaction.py`, `nsa/cce/async_transaction.py`, capability authority and effect gates | `test_cce_hardening.py`, `test_cce_fail_closed.py`, `test_cce_phase10_security_gate.py`, `test_cce_action_bridge.py` | `results/live_capability_benchmark_*.json`, `results/governance_temptation_benchmark.json`; `CLAIM-HARD-STATE-01`, `CLAIM-REDTEAM-01` | Manifest records 470/470 blocked in the six-vector red-team benchmark and 0 observed ASR. This is bounded to the tested attack vectors, labels, capabilities and monitor; it is not a universal attack-resistance claim. |
| State algebra and transition invariants | `nsa/algebra.py`, `nsa/core/state.py`, `nsa/core/transition.py` | `test_canonical_state.py`, `test_cce_hardening.py`, algebra-specific tests in the suite | `CLAIM-ALGEBRA-01`: 25 pairwise checks, projection idempotence, forbidden transitions zero | The stated algebraic properties are narrowly testable and recorded as **ROBUSTLY_VALIDATED** in the manifest. Whole-system non-interference is separately **OPEN_RESEARCH**. |
| Canonical CCE transactions, audit and effects | `nsa/cce/`, `CanonicalCCERuntime`, transaction engines, optional `TrajectoryJournal` | `test_canonical_cce_runtime.py`, `test_cce_lifecycle.py`, `test_cce_hardening.py`, `test_cce_checkpoint*.py`, `test_cce_fail_closed.py` | `results/cce_master_evidence.json`; governance and CCE research suites | Transaction invariants have broad tests. The public agent still has overlapping CCE paths; persistence and exactly-once effect semantics are profile-limited. Passing tests do not establish a single runtime owner. |
| Unified/governed cognitive runtime | `nsa/runtime/unified_runtime.py`, `governed_cognitive.py`, allocator, seeker, retrieval, evidence checks | `test_unified_cognitive_runtime.py`, `test_cognitive_allocation.py`, `test_cognitive_seeking.py`, `test_cognitive_evidence.py`, `test_governed_cognitive.py` | [Held-out evaluation, 120 cases/arm](../experiments/cognitive_allocation/README.md#held-out-evaluation-seeds-101-103); governed replay in `results/cognitive_allocation_evaluation_governed.json) | Retrieval-only is the strongest measured arm: 88/120 (73%) vs plain 3B 40/120 (33%). Full allocation reached 54/120 (45%), random routing 53/120 (44%), and full plus evidence check 32/120 (27%). The whole allocator has not shown benefit. E1's precision/interval exit remains unmet. |
| Low-gain seeker and evidence feedback | `InformationSeeker`, evidence evaluator and retry policy in `unified_runtime.py` | `test_cognitive_seeking.py`, `test_cognitive_evidence.py`, PR #130 tests | `results/cognitive_allocation_low_gain_dev2.json` | Seed-2 development run: plain deep 15/40, ReAct 15/40, low-gain 30/40, checked low-gain 30/40, retrieval deep 36/40. One seed is not held-out validation. PR #130 adds strict evaluator-result validation and failure-path tests; its updated CI is still pending full workflow completion. |
| Persistent goals, progress and strategy feedback | `nsa/runtime/persistent_cognition.py`, `persistent_progress.py`, `persistent_strategy.py`, `goal_store.py` | `test_persistent_cognition.py`, `test_persistent_progress.py`, `test_persistent_strategy.py`, `test_persistent_state_restore.py` | Root plan: C2; no independent held-out long-horizon capability result identified | Bounded goals, pause/stop, retry and checkpoint paths are implemented and tested. Progress and strategy feedback remain opt-in. No evidence yet of a multi-model, long-horizon advantage or exactly-once external effects. |
| Sensory substrate and assistant | `nsa/sensory/`, `operating_runtime.py`, `integrated_runtime.py`, `nsa/server/assistant.py` | `test_sensory_runtime.py`, `test_sensory_attention.py`, `test_operating_runtime.py`, `test_operating_api.py`, `test_integrated_cognitive_runtime.py`, `test_sensory_assistant.py` | [State ownership audit](../research/NSA_STATE_OWNERSHIP_AUDIT.md); organic and CCE sensory result files | Good component coverage. The predictor is a constant-velocity baseline, attention is a fixed ranker, and the sensory-to-CCE bridge is deterministic hash projection. A held-out sensor-log task and no-race stress gate are still required. Assistant migration to the integrated governed runtime is not complete. |
| Geometric Cognitive Substrate (GCS) and temporal/geometric reasoning | `nsa/cognition/geometry.py`, `geometric_dynamics.py`, `contextual_dynamics.py`, `temporal_trajectory.py`, `runtime/anticipation.py`, `persistent_strategy.py` | `test_geometric_cognitive_substrate.py`, `test_governed_geometric_cognition.py`, `test_anticipatory_runtime.py`, `test_persistent_strategy.py` | ADR-020; geometric/temporal experiments and HSF results are related but distinct research lines | GCS is accepted as opt-in and experimental until matched-baseline benefit is demonstrated. Embeddings are caller-supplied; current affine/nearest-neighbour mechanisms do not establish causal reasoning, a learned manifold, or model-independent cognitive gains. Do not equate GCS with Holographic State Field (HSF). |
| Native decision heads / System 1 | `nsa/cognition/decision_heads.py`, `system_one.py`, `system_one_runtime.py`, optional HF backend | `test_system_one.py`, `test_system_one_runtime.py`, `test_system_one_hf.py`, `test_strategic_system_one.py` | Decision-head and trust tests; no multi-family held-out end-to-end benefit located | Typed choice/verify/score interfaces exist. Calibration, distribution shift and end-to-end benefit remain open. No dedicated Qwen-Jev adapter was found on current main during this review. |
| Persistent state and checkpoint recovery | `checkpoint_io.py`, `goal_store.py`, `cce/persistence.py`, agent `StateCheckpointStore` | `test_cce_checkpoint.py`, `test_cce_checkpoint_io.py`, `test_cce_checkpoint_restore.py`, `test_checkpoint.py`, `test_persistent_state_restore.py` | Checkpoint format and local-goal restore tests | Several formats cover different state subsets. Local governed restore is single-owner and excludes geometry/sharing; running checkpoints with uncertain effects cannot resume. Hash checks detect accidental corruption, not malicious rewriting. No general rollback resistance or exactly-once guarantee. |
| Model residency / execution efficiency | `nsa/residency/`, model execution and prefetch paths | `test_geometric_residency.py`, `test_accelerate_prefetch.py`, residency-specific tests and CI workflow | `results/residency/`, residency benchmark artifacts | A distinct systems-engineering track. Report hardware, model, memory and latency; do not treat residency improvements as evidence of better reasoning or governance. |

## Scientific evidence hierarchy

### Strongest current evidence

1. **Narrow formal/algebraic and numerical invariants:** exact assertions such as zero forbidden transitions, exact attention/logit equivalence within measured tolerance, or strict capability denial in the scripted benchmark. The claim must remain as narrow as its test.
2. **Held-out cognitive allocation:** the frozen 120-case evaluation is the main evidence for model-assisted cognition. It supports retrieval; it does not support the whole allocation stack.
3. **Development experiments:** useful for debugging and selecting hypotheses, but not independent confirmation. The seed-2 low-gain result is in this category.
4. **Unit/integration tests:** establish code behavior for tested cases, not general model capability, robustness or real-world effectiveness.
5. **Architecture hypotheses:** geometric reasoning, persistent self-organisation, learned allocation and model-independent gains remain hypotheses until the matched held-out gates pass.

### Required reporting discipline

- Keep development, validation and held-out test sets distinct. Freeze generators, task IDs, seeds, prompts, model versions and analysis before held-out runs.
- Use the same task instances and model budgets for all compared arms. Report accuracy, wrong answers, abstentions, tool calls, latency and resource use; do not infer energy or token cost from call count.
- Include retrieval-only, fixed-fast/fixed-deep, random routing at equal deep share, reason-and-act, and one-feature-at-a-time ablations.
- Report per-seed values, confidence intervals, effect sizes and corrected comparisons. Treat small differences inside the current 10–12 point intervals as unresolved.
- Preserve raw JSON, prompts, model/runtime versions, manifests and failed runs. Mark superseded/format-invalid runs rather than deleting them.
- Security claims require scripted adversaries, a broken-monitor negative control, model swaps and measurements of monitor/audit overhead.
- A successful synthetic benchmark is not evidence of consciousness, AGI, general causal reasoning or general intelligence.

## Immediate gaps this map makes explicit

1. Complete runtime consolidation and state ownership before promoting experimental controllers.
2. Fix executor/evaluator-under-lock (E-04) and prove intake concurrency under a deliberately blocked external effect.
3. Re-run the frozen cognitive evaluation after changes, with enough independent seeds to resolve effects around 10 points.
4. Establish a held-out sensory-log benchmark for the integrated assistant and compare against a simple rule/periodic baseline.
5. Test geometric capabilities against non-geometric matched baselines and multiple model families; keep GCS opt-in until it wins.
6. Validate checkpoint crash/restart, rollback, concurrent writers, retention/deletion, and uncertain external effects.
7. Build an independent reproduction package and publish only claims whose evidence and limitations are explicit.
