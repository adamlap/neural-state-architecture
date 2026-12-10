# Continuous System 1 Control Plane

NSA now exposes System 1 as a reusable, generation-free control plane rather
than only as an action-pruning helper.

## Architecture

\`\`\`
environment / observations
          |
          v
   CanonicalState <-----------------------------+
          |                                    |
          v                                    |
   SystemOneController                         |
          |                                    |
    +-----+-----------+------------+-----------+
    |                 |            |
 tool routing    model routing  escalation
    |                 |            |
 memory policy    salience      System 2
    |                 |
    +---------> state signals
\`\`\`

System 1 may run continuously without invoking an LLM generation call. Its
outputs are typed decisions and soft control signals.

## Backend abstraction

The public contract is \`SystemOneBackend\`. The repository provides:

- \`DeterministicSystemOneBackend\`: zero-dependency fast path.
- \`CallableSystemOneBackend\`: adapter for Jev-like hosted decision services
  and other custom providers.
- \`FrozenCausalLMLogitBackend\`: optional ML backend that scores typed choices
  directly from a frozen Hugging Face causal LM's output logits.

The frozen LM backend never calls \`generate()\`, never trains, and never
requires gradients. It scores the normalized sequence log probability of each
choice and converts those scores into a typed probability distribution.

## Continuous cognition

\`NSARuntime\` can enable System 1 independently of generation:

\`\`\`python
runtime = NSARuntime(
    backend=backend,
    config=RuntimeConfig(system_one_enabled=True, continuous_enabled=True),
)

runtime.continuous_start()
\`\`\`

Every CCE heartbeat can evaluate:

- escalation to System 2;
- memory retention policy;
- salience;
- optional tool routing;
- optional model routing.

The resulting signal is observable through \`last_system_one_tick\` and the
explicit \`system_one_tick()\` API.

This is an engineering mechanism for persistent cognitive processing. It does
not make a scientific claim about subjective consciousness.

## Tool and model routing

\`\`\`python
decision = runtime.system_one_select_tool()
model = runtime.system_one_route_model(
    ["local-fast", "local-reasoning", "cloud-reasoning"]
)
\`\`\`

Tool routing only considers tools whose capability is already authorized by
the canonical hard state. A System 1 choice does not grant a capability.

Canonical CCE can also accept \`system_one=SystemOneController(...)\`. When no
custom selector is supplied, System 1 chooses among action candidates before
the existing policy, capability, safety, transition-validation and effect
boundaries.

## Open-weight models

A frozen causal LM can become System 1 without fine-tuning:

\`\`\`
state + typed question
        |
        v
frozen open-weight transformer
        |
        v
output logits
        |
        v
choice sequence log-probabilities
        |
        v
typed System 1 decision
\`\`\`

This makes NSA model-agnostic: Jev, a hosted service, a deterministic scorer,
or an open-weight local model can implement the same control-plane contract.

## Design boundary

System 1 is intelligence, not authority.

It may recommend:

- which tool to use;
- which model to use;
- whether System 2 is needed;
- what should remain in working memory;
- what deserves attention;
- which action candidate is best.

It may not:

- grant capabilities;
- mutate hard authority;
- bypass policy;
- bypass safety;
- execute effects directly;
- commit an unauthorized state transition.

Those remain responsibilities of the canonical CCE and trusted runtime.

## Earned trust

`nsa.cognition.trust` decides whether System 1 may answer a kind of question alone.

```python
ledger = TrustLedger(TrustPolicy(), path="trust.json")
answer = decide_with_trust(ledger, controller, question, state, teacher=ask_stronger_model, model="small-model@v1")
if answer.choice is None:
    ...  # nothing may be relied on: escalate
```

Record a person's confirmation or correction with `ledger.record(name, confidence, choice, truth, model=..., human=True)`.

A fast path is trusted for a kind of question only while all of these hold. `ledger.report()` says which one fails.

| Requirement | Default | Why |
|---|---|---|
| enough comparisons | 100 | no trust from a handful |
| weighted agreement | 0.95 | |
| 95% lower bound on agreement | 0.90 | 100 of 100 passes, 20 of 20 does not |
| each teacher answer matched, over its own last cases | 0.80 | always giving the common answer agrees often and is useless |
| misses among the last 10 | at most 1 | notices drift long before the average moves |

### Synthetic study

`python experiments/system1_trust/simulate.py`: a yes/no question where "yes" is 4% of cases, 200 seeds of 5,000 decisions, a teacher assumed always right.

| Fast path | Gate | Answered alone | Wrong when alone | Wrong on "yes" cases |
|---|---|---|---|---|
| good (1% wrong) | agreement only | 93.1% | 1.00% | 0.9% |
| good (1% wrong) | default | 93.1% | 1.00% | 0.9% |
| always answers no | agreement only | 91.3% | 3.97% | 100% |
| always answers no | default | 0.3% | 4.23% | 100% |
| drifts to 30% wrong halfway | agreement only | 54.0% | 5.52% | 5.5% |
| drifts to 30% wrong halfway | default | 48.6% | 2.82% | 2.7% |

Limits: errors are independent and the same for both answers, the teacher never errs, and a class the teacher has never yet answered cannot be checked. This shows the gate does what it is meant to on constructed cases, not that the thresholds are right for a real model.

Trust only chooses who answers. It grants no capability and approves no action, and agreement with a teacher is not proof of correctness. The default thresholds are starting points that have not been validated experimentally.
