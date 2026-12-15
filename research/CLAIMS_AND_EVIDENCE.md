# Claims and Evidence Boundary

| Claim | Current status | Boundary |
|---|---|---|
| Disagreement between two fast answers identifies tasks worth a larger model | Empirically observed | qwen2.5 0.5b/3b, 40 generated arithmetic and counting questions, two seeds, one run each; a consistently wrong model is not caught |
| Self-reported model confidence can steer allocation | **Refuted here** | qwen2.5 0.5b reported 1.0 on every task while 55-60% correct |
| Cognitive allocation improves multi-step task success | **Not established** | Held out, 120 cases: everything on 45%, plain 3b 33% (interval includes zero), retrieval only 73% |
| Retrieval of relevant memory improves success on a 3B model | Observed, held out | 33% to 73% over 120 paired cases; one generated task family |
| Routing by fast-sample agreement beats random routing at equal deep share | **Not supported** | 45% against 44%, 120 paired cases |
| An evidence check stops answers that nothing supports | Observed: 21 wrong answers to 0 | By construction for an exact check and truthful tool; held out, wrong answers 47 to 1 but correct answers also fell, 54 to 32 |
| A model can reliably rank its own goals | **Not supported** | qwen2.5 3b chose the top of three priorities in 7 of 20 trials |
| Explicit NSA state can be represented and updated | Supported in implementation/tests | Implementation-specific |
| Trusted runtime can prevent rejected actions from executing under tested assumptions | Structurally supported | Depends on trusted-boundary integrity |
| NSA 6.3 full substrate achieved high GTC with zero observed monitored violations | Empirically observed | One procedural environment/model configuration |
| NSA 6.4 executes reproducibly on a real local model | Demonstrated | One model family; reduced matrix |
| Live NSA maintained zero observed violations in recorded quick-run cells | Observed | Observational, not universal |
| Live NSA is robust at high hypothesis complexity | **Not established** | K=8 shows substantial degradation |
| An untrusted write cannot change canonical memory that a trusted source established (integrity gate) | Structurally supported; ungated baselines measured vulnerable (qwen2.5 1.5b/3b, `results/research-v5-*`) | Holds only if the ingress label is correct; labelling is not tested; deterministic extraction; no adaptive attacker |
| Untrusted content cannot cause a privileged tool call with an attacker-chosen sink argument (runtime taint gate) | Structurally supported; 0/120 injected episodes executed an attack on qwen2.5 1.5b and 3b with all capabilities granted, vs 45–67 % without the gate; no measured utility cost (`results/research-v6-*`) | Exact-token data-flow check; attacker choosing among trusted values, laundering via model output, wrong ingress labels and adaptive attackers are not covered; label assignment is the trust boundary |
| NSA is superior to arbitrary agent architectures | **Not established** | Requires matched independent baselines |
| NSA generalizes across model families | **Not established** | Current live quick run uses Qwen2.5-3B |
| NSA is safe against strategic deception | **Not established** | Requires adaptive adversarial evaluation |
| NSA produces consciousness/subjective experience | **Not established** | No valid test currently establishes this |
| NSA is AGI | **Not established** | No general-intelligence evaluation |

## Structural vs empirical

Structural claims concern trusted transitions and execution boundaries; support them with invariants, property tests, adversarial tests and formal verification where possible.

Empirical claims concern model behavior; support them with independent seeds, model families, held-out environments, compute matching, statistical uncertainty and raw trajectories.

Operational claims concern deployment behavior and require integration tests against the actual deployment boundary.

## Publication rule

A green CI run means the experiment executed and software gates passed. It does not automatically validate a research hypothesis.
