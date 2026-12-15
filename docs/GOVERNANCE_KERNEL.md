# Governance kernel

`nsa.governance` is the one mediated path to owned state and governed tools
(milestone K2). The runtimes do not use it yet (milestone R1).

```python
from nsa.governance import IdentityRegistry, ReferenceMonitor, hmac_proof
from nsa.enforcement import PolicyEngine
from nsa.policy import NSAPolicy

registry = IdentityRegistry()
monitor = ReferenceMonitor(registry, PolicyEngine(NSAPolicy()))

registry.enrol("adam", "hmac-key", key)                     # operator
challenge = registry.challenge("adam")
session = registry.open_session("adam", challenge, hmac_proof(key, challenge))

diary = monitor.create_domain(session, "memory", "diary")
record = monitor.write(session, diary, "note")
```

## Identity

The operator enrols each principal with a kind of proof: `token` (a secret,
stored as a digest) or `hmac-key` (challenge and response; the key is never
sent, but the registry holds it). Public keys plug in as another
`ProofVerifier` that stores public material and checks a signature over the
challenge; no signature verifier ships yet. A retired name is never reused.

## Ownership

- One domain per owner, category and scope. Only the owner grants access.
- A record carries every domain its content came from, including everything the
  writing session had read, and needs every one of those owners to allow a
  reader. An owner's revoke therefore reaches copies.
- A tool runs only if the operator registered it, the operator granted it to the
  principal and the policy allows it. Escalations and approval requests do not run.
- Every decision is written to the audit log before it takes effect.

## What it does not protect against

- **Code holding the monitor or registry object is trusted.** Models and
  participants must only get a session.
- **Lineage follows a session, not a memory.** Content the caller carries into a
  new session loses its origins.
- **Read permission is not yet a limit on disclosure.** A permitted reader can
  send what it read through a tool it may use (planned with composition, K3).
- Writing into another owner's domain makes the content theirs.
- A model rewording data in its answer, and a compromised host, are out of scope.
- Nothing here persists except the audit log.
- Grants cannot be delegated (audit E-06).
