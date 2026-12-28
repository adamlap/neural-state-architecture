# Governance kernel

`nsa.governance` is the one mediated path to owned state and governed tools
(milestone K2). The cognitive runtime can run on it; other runtimes do not yet.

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

## Sharing between owners

A **composition** states who takes part, why, how many records each participant
may be handed, and for how long. It is not an identity and holds no authority.

```python
cid = monitor.compose(a, ["a", "b"], purpose="book a meeting", limit=2, seconds=600)
monitor.join(a, cid); monitor.join(b, cid)
monitor.offer(a, cid, record)          # only a record's owners can offer it
monitor.read_shared(b, cid, record)    # every other owner must have offered it
monitor.contribute(b, cid, "Monday")   # joint: owned by everyone it came from
monitor.terminate(a, cid)              # any participant, or expiry
```

- While a session holds another owner's content from a composition, it cannot
  write to memory, knowledge, identity or policy. `approve_promotion` and
  `promote` are the way to keep something; `revoke_release` takes it back.
- At the end, what was written while holding that content loses its value and
  keeps its lineage (`ancestors`). The session that held it cannot write again.
- `delete` does the same for one record, at its domain owner's request.
- The invariants are the code of the monitor. Their digest is in every audit
  entry written through it, and the monitor refuses changes to its own checks.

**Limits**

- The purpose is recorded, not checked. The monitor cannot tell whether a record
  serves it, or what a reader does with what was handed over.
- Holding follows a session. A participant who opens a new one, or whoever
  received the value, can retype it.
- A tool can still be sent held content.
- A direct `grant` on a domain still needs no purpose or limit.
- Compositions, promoted copies and deletions are kept in memory only; saving a
  local snapshot then refuses.
- `GovernedCognitiveRuntime` does not use compositions yet.
- A tombstone is information about its owner. Where a legal duty requires erasing
  lineage too, this is not enough.

## Integrity labels

Every record is `trusted` or `untrusted`. Retrieved data and sensor input are
untrusted; a caller marks other outside data with
`integrity=IntegrityLabel.UNTRUSTED`. A record built from, or written after
reading, untrusted data is untrusted too. Register a tool with
`requires_trusted=True` to refuse it once a session has taken untrusted data in.
This is coarse: it also applies after a harmless lookup. Open a new session to
start clean. The label says where data came from, not whether it is true.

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

## Cognitive runtime on the kernel

`GovernedCognitiveRuntime` needs no identity setup for one user:

```python
from nsa.governance import local_session
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime

runtime = GovernedCognitiveRuntime(monitor, local_session(registry), model)
```

Memory and observations enter through the monitor, conclusions are recorded as
`inferred`, and tools are authorized and run by the kernel. Another owner's
memory arrives with `share_in` and leaves, with the conclusions recorded from it,
when consent is revoked. Goals and needs are not removed, and the same session
keeps the former owner's veto on what it writes later.
