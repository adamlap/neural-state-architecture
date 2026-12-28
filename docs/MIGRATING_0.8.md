# Migrating from 0.7 to 0.8

| If you | Change |
|---|---|
| Pass a grant issuer to `CapabilityAuthority` | Use `issuer_id=`. The first argument is now the secret key, as bytes. |
| Relied on the built-in demo secret | It is gone. Without a key, tokens work only inside the running process. Set one with `CapabilityAuthority.from_environment()`. |
| Keep signed tokens across the upgrade | Mint them again; the signed format changed. |
| Pass a string as `approval_token` | Build the gate with `CapabilityGate(approver=...)` and pass a token from `grant_approval(approver, name, args, kwargs, caller=...)`. Arguments must be plain JSON values. |
| Expect `CapabilityGate` to run actions marked `ESCALATE` | It refuses them. |
| Use an authorizer without a tool registry | It now sees risk 1.0, not reversible and no capabilities. Register your tools. |
| Import `nsa.core.omega.ProvenanceRecord` | `LineageRecord` |
| Import `nsa.verifier.Capability` | `EscalationTicket` |
| Import `nsa.server.system1.Decision` | `ThoughtDecision` |
| Reopen a local checkpoint saved by 0.7 code | It loads, but every record is treated as untrusted. |
