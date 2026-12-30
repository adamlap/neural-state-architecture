# Changelog

Format loosely follows [Keep a Changelog](https://keepachangelog.com/). Versions
before 0.6.0 were not documented here; see git history.

## [Unreleased]

### Long-running journals

- Fixed: with a trajectory journal, `NSARuntime` heartbeats that change nothing are no longer recorded. They made up almost all of an idle runtime's journal. Without a journal, a heartbeat still advances the step.
- Reading `CanonicalCCERuntime.trajectory` copies only the records added since the last read, not the whole history. The copies stay in memory.

### Searching memory by meaning

- `MemoryRetriever(embed=..., by_meaning=True)` ranks by similarity alone, keeping the last place for a match on rare words. By default every shared word counts for more than the similarity, so long records full of everyday words can hide the right one. Off by default.

### OpenAI-compatible API

- `nsa.api.OpenAI` / `AsyncOpenAI`, `nsa serve` and `make binary`: security on or off, automatic or custom policy, performance or intelligence mode. See `docs/API.md`.

### Answering from the closest line

- `ask_from_line` repeats the lines closest to the question and asks once more when the answer stands in none of them. On questions about 300 events, correct answers rose from 67 to 81 of 88 with Qwen 3B; on notes in other words, from 45 to 53 of 60. `again=False` saves the second call.
- `render_context` marks the newest of several readings as the latest, and `COPIED_LINE` says that what was seen last still holds.

### Remembering a long run

- Observations that leave the recent window are kept word for word as `state.past_events`, identical ones once with a count, and the matching ones are shown to the model. On questions about 300 events, correct answers rose from 40 to 62 of 88 with Qwen 3B. `max_past_events=0` turns it off. Older checkpoints still open; versions before this one cannot open new ones.
- `render_context` shows how often an observation was repeated, and readings that differ in one number as the newest value.
- `COPIED_LINE`: like `COPIED_ANSWER`, for prompts that also list events.

### One prompt for NSA's state

- `render_context(context, instructions, max_tokens=..., count_tokens=...)` writes the runtime's state as a prompt for any text model and holds the whole prompt under the limit.
- `COPIED_ANSWER`: reply instructions that have the model copy and judge a note before answering. Correct answers on notes in other words rose from 21 to 40 of 60 with Qwen 3B.

### Smaller checkpoints

- Governed checkpoints store lineage as ranges of records, so they grow in step with the records and not with their square. Nothing is lost. Older checkpoints still open; versions before this one cannot open new ones.
- A save no longer rereads the file it wrote itself. It still does when another writer changed it.

### Thinking again when unsure

- `ConfidenceAllocator`: the fast model answers first, and the deeper one is asked only when that answer was improbable. Off by default: it saves time, and always using the deeper model stays more accurate.
- `answer_probability` turns a server's word probabilities into the confidence it needs.

### Sensory assistant answers from checked log lines

- With models of 3B and up, `ask()` has the model copy the log line it answers from. NSA compares the copy with the log and asks again when that line does not exist. `SensoryAssistant(quote_first=False)` turns it off; `ask()` also returns the line as `quote`.
- The check that holds back answers without a log line no longer deletes denials in the model's own words, such as "None of the log lines mention applause".

### Ready-made evidence check

- `AnswerInResults`: `evidence=AnswerInResults()` rejects answers that no tool result supports. Off by default; meant for answers copied from results, not worked out.
- `AnswerInResults(lookups=2)` accepts "not stated" only after two lookups, for searches that can miss.
- An `evidence` check may offer `for_task(task)` to take the task into account.

### Better defaults

- **Changed behaviour:** `UnifiedCognitiveRuntime` now retrieves relevant memory, focuses goals and needs, and keeps averages of the model's judgements without configuration. Pass `retriever=None`, `focus=None` or `appraiser=None` to turn one off. See `docs/DEFAULTS.md`.
- `MemoryRetriever(fallback=True)`, used by default, shows the most recent records when nothing clearly matches.
- The averages are mentioned only when a question asks how things are going, so fact recall is unaffected.

### Latent state (experimental, opt-in)

- `CognitiveRuntimeState.latent` and `CognitiveProposal.latent`: vectors a model keeps between steps, owned, bounded and cleared by the core.
- `LatentTransformersModel`, a Qwen adapter that needs no training. It keeps one vector per token and uses a GPU when PyTorch sees one. It does not beat text retrieval. See `docs/LATENT_STATE.md`.

- `UnifiedCognitiveRuntime(appraiser=...)`: the core keeps running averages of judgements about observations, plus the model's confidence, and shows them to the model. `LatentTransformersModel.judge` scores mood.

### Windows

- Runs on native Windows: `scripts/setup_windows.ps1`, `docs/WINDOWS.md` and a Windows test job.
- Fixed: saving a checkpoint could fail on Windows while another thread had the file open.
- The benchmark memory guard now reads free memory on Windows.

### Fixed

- The server's model routing failed when the fast and main roles used the same model.

## [0.8.0] - 2026-12-28

Breaking release. See [migrating from 0.7](docs/MIGRATING_0.8.md).

### Sharing between owners

- `ReferenceMonitor` compositions, promotion, deletion and `ancestors`; all ten Spec acceptance tests. See `docs/GOVERNANCE_KERNEL.md`.
- A record's parents now include everything the writing session read, not only what it named. Any owner of a record can see its lineage.
- The monitor refuses changes to its own checks, and audit entries carry their digest.

### Changed

- `nsa.governance`: identities with pluggable proofs, owned state domains and a reference monitor (Spec tests 1, 3, 7, 10).
- **Security fix:** `CapabilityGate` no longer runs an action the policy marked `ESCALATE`.
- **Breaking security fix:** `CapabilityGate` no longer accepts any non-empty `approval_token`. Pass `CapabilityGate(approver=...)` and a one-use token from `grant_approval(approver, name, args, kwargs, caller=...)`; arguments must be plain JSON values. Without an approver, actions that require approval do not run. Used tokens are remembered in memory only.
- **Breaking** renames, to give each name one meaning: `nsa.core.omega.ProvenanceRecord` is `LineageRecord`; `nsa.verifier.Capability` is `EscalationTicket`; `nsa.server.system1.Decision` is `ThoughtDecision`. Migrate by renaming the import; release these with a version bump.
- The safety kernel no longer imports PyTorch; epistemic types moved to `nsa.core.epistemic_types` and are still exported by `nsa.epistemic`.
- `UnifiedCognitiveRuntime`, `CapabilityGate` and the authority monitor write to a hash-chained `AuditLog`, optionally persisted.
- **Breaking:** one `CapabilityAuthority` now holds standing grants and mints signed tokens. Pass the grant issuer as `issuer_id=`; without a key it uses a random secret, and the public demo secret is gone. Old import paths still work.
- **Breaking:** without a tool registry, authorizers no longer see model-supplied action risk or capabilities.
- Direction: NSA now aims to manage a model's thinking, not only hold its state. `PLAN.md` rewritten; the previous roadmap moved to `docs/history/`.
- `UnifiedCognitiveRuntime` no longer holds its state lock while the model is thinking.
- `UnifiedCognitiveRuntime` no longer holds its state lock while a tool runs, so a tool may record evidence without deadlocking.
- Fixed: reading the sensory assistant's log or summaries while events arrived could raise `deque mutated during iteration`.
- **Security fix:** signed capability tokens now keep field boundaries. Tokens signed by earlier code no longer verify.

### Added

- Integrity labels in `nsa.governance`: retrieved and sensed data is untrusted, the mark is inherited and cannot be lowered, and a tool registered with `requires_trusted=True` refuses a session that has taken untrusted data in. Snapshots saved before this reopen as untrusted.
- Opt-in cognitive allocation for `UnifiedCognitiveRuntime`: depth choice with a decision ledger and fast-model agreement check, goal and information-need focus, memory retrieval (words, optionally embeddings), information seeking through the authorizer, and an evidence check that rejects unsupported answers. Measurements and limits: `experiments/cognitive_allocation/`. A held-out evaluation (120 cases, 11 arms) shows retrieval helps and the combined features do not beat retrieval alone.
- Sensory expectations, usable without PyTorch (`nsa.sensory` now loads its names lazily): `SeasonalBaseline` (what is normal for each stream at this time of day, surprise in bits, numbers and states alike), `EventExpectations` (learned "A is followed by B", and noticing when B does not come), `SituationSpace` (a learned projection where similar moments are close, for recall) and `attribute` (which inputs explain an aggregate, with ranges). In a simulated house they caught 50 of 60 anomalies at 3 alerts a day where the next-value predictor caught 11 (`experiments/sensory_house/`).
- Learned semantic conditions (`nsa.cognition.conditions`): a yes/no question given by examples, judged on sentence embeddings you supply, learning from a teacher, answering alone only past a leave-one-out margin and once the trust ledger allows, and combinable with AND / OR / NOT alongside exact rules. Untrusted text never teaches; a person's verdict cannot be overwritten by a teacher. Needs NumPy. Study and its limits: `experiments/semantic_conditions/`.
- Earned trust for System 1 (`nsa.cognition.trust`): `TrustLedger` and `decide_with_trust` let a fast model answer alone only after it has agreed with a teacher often enough on confident decisions of that kind; it is spot-checked, a person's verdict counts more, a new model version starts from nothing, and the ledger can persist. Overall agreement is not enough: it is judged by its lower confidence bound, every teacher answer must be matched on its own (so always giving the common answer earns nothing), and two recent misses revoke trust. Opt-in. Tested with synthetic decisions only (`experiments/system1_trust/`).
- Fixed: `PersistentCognitiveState.restore_from` now restores the normative and memory channels too.
- Important events are no longer lost in the quiet period; leaving needs 10 s and no movement; periodic recap of counted facts (`nsa/server/recap.py`, no model call; its period starts when sensors come on); background relearned after light settles.
- Camera warm-up handling and periodic background relearning (ghost foreground from a dark first frame removed); light flicker as one event; periodic model summary of recent events (every 2 minutes with activity).
- Backend-first sensing: frame perception (`nsa/sensory/vision.py`, ported from the dashboard's JavaScript and checked frame by frame against it: 3700 frames, 0 label/detail differences), sound labels (`audio.py`) and object events (`objects.py`) now run on the server behind `POST /frames`, `/audio`, `/detections`; the page is a thin capture client. Debounced presence (`presence.py`) turns a flickering detector into stable appeared/left events and "in view for N minutes" thoughts without the model. `nsa.client.NSAClient` and `docs/SENSORY_BACKEND.md` for other projects. Raw frames are recorded beside the session log for replay (`experiments/arena/replay_frames.py`). Trigger no longer saturates on flickering labels; lights need a uniform change.
- Replay of recorded sessions (`experiments/arena/replay.py`); expectation flicker guard (2 s confirmation, retraction by the opposite event); sensor-text sanitiser against prompt injection; interoception (model latency and backlog, trigger back-off); idle consolidation of old episodes; `EmbeddingIndex` slot for future image/audio embeddings (not wired to a model).
- System 1 (`nsa/server/system1.py`): fast learnable layer between the hard-coded perception and the language model. Nearest-prototype over motion features (waving, up-and-down, direction, lights, scene change) answers with a sentence template and no model call, abstains when unsure, learns from the model's answers and from the dashboard's Teach box (`POST /teach`). Perception now separates up-and-down and irregular (circling) repetition from waving. Arena: bouncing/circling scenarios, 47/47.
- Arena (`experiments/arena/`, `make arena`, `make arena-language`, `research/ARENA_LOG.md`): synthetic video scenarios (5 jittered seeds) run through the dashboard's real perception code, the real operating runtime and the language layer, scored by rules with a regression-flagging history. Perception and pipeline 30/30; real-model language criteria 1-3 of 3 per run at 3B.
- Session log (`logs/operating/latest.jsonl`), JS-error and perception reporting from the page, opt-in debug snapshot, and `make serve-operating-dev` (auto-restart on code change, page auto-reload).
- Webcam perception at 80x60: motion location, size and direction, slow-mover tracking, waving, foreground box and a live overlay; a 16x12 thumbnail goes to the core. Thought prompt: constant system prompt, rule-based sensor summary, quality gate, grounding retry, 5 s settle.
- Habituation (`nsa/sensory/percepts.py`), model-written expectations (`nsa/server/expectations.py`) and multi-timescale context (`nsa/server/context.py`) in the dashboard's language layer; `settle_seconds` (server default 3 s) lets a situation unfold before the model reads it. Stub-model measurements in `research/HABITUATION_EXPECTATIONS.md`: 60 -> 10 model calls at equal accuracy on distinct situations, an accuracy cost on confusable ones, and expectation scoring that is exact on a clean event stream but wrong 20-40% of the time at 2-6 spurious events per minute.
- `experiments/organic/thought_trigger_cost.py` + `research/THOUGHT_TRIGGER_COST.md`: on 5 synthetic 10-minute scenes the surprise trigger woke the (stub) model 45 times and caught 38 of 45 events, against 2.8 for a timer with the same budget and 15,000 calls for per-frame calling. Discrete perception events now carry their own trigger drive (they were missed 0/15 before); the figure is tuned on the same scene generator, so treat it as optimistic.
- Object events (browser, opt-in): coco-ssd (tfjs 4.22.0 / coco-ssd 2.2.3, loaded lazily from jsDelivr, weights from Google storage) names what the webcam sees and emits "person appeared / moved to the left / left" events with confidence >= 0.6, 2-frame confirmation and 3-frame leave hysteresis. The event logic is unit-tested under node with synthetic detections (`tests/test_dashboard_js.py`); the detector itself has not been run in a real browser by me.
- Watches (`POST /watches`, `DELETE /watches/{id}`): the user, or the language model through a final `WATCH: <phrase>` line in a thought, asks the core to pay extra attention to matching events. NSA-side limits: 3-60 plain characters, <= 6 words, <= 5 active, model requests expire after 5 min; a watch only adds trigger drive and raises the salience of matching signals to >= 0.95 (so it steers the attention competition) and can do nothing else. Matching is by content words with a small synonym table (leaves/left/gone, appears/enters, ...).
- Autonomous thought for the operating dashboard: a leaky integrate-and-fire `ThoughtTrigger` adds up sensor surprise and label changes; when it fires (refractory 20 s) the language model writes one short thought from a count digest of the last 30 s plus its previous thoughts, and the thought is stored in NSA memory as untrusted text (`GET /thoughts`, `POST /assistant/thinking`, dashboard "Its own thoughts" with a tension bar). Calm scenes never call the model. Live (qwen2.5:3b, scripted): 40 calm frames -> 0 thoughts; a burst of changing movement -> 1 thought. Thought quality is only as good as a 3B model reading counts; it does not yet act on or steer the sensors.
- Operating dashboard language layer (`nsa/server/assistant.py`, `POST /ask`, `GET /assistant`; `--model`, `--no-assistant`): sensor events now carry a short label; runs of identical labels become episodes written into an `NSARuntime` as untrusted `sensor` observations; the language model is called only when a question is asked, with the recent log plus older lines NSA retrieves. Webcam labels (3x3 motion grid, brightness jumps, scene change), microphone labels (silence/quiet/voice-like/loud/sudden, a rough band-energy rule) and typed text are produced in the browser. Measured live with qwen2.5:1.5b: it answered location/typed-text questions correctly (6 s) but missed a logged "voice-like sound". Browser capture itself is unverified (frame logic checked with synthetic frames in node).
- `RuntimeConfig(auto_tune=True)` / `nsa.autotune.auto_config(backend)`: detect the attached model's size and switch on the measured-good options (all-CPU threads, provenance window, grounded answer reuse, direct answers; pinned memory prefix for models >= 7B, raw-line fallback below). Explicit settings win; unknown models get the conservative set.
- `RuntimeConfig(answer_from_memory=True)`: a plain lookup covered by exactly one stored key returns the stored value with no model call. `pin_memory_prefix` now falls back to retrieval when memory outgrows `pin_memory_max`.
- Speed options, all off by default (research/SPEED_MODEL_CALLS.md): `RuntimeConfig(compact_memory=True)` (memory rows without VERSION/STATUS), `RuntimeConfig(pin_memory_prefix=True)` (whole memory as a constant, KV-prefix-cacheable prompt prefix: 1.6x on the 7B at unchanged accuracy, 1.8x on the 1.5b but accuracy 1.00 -> 0.79), `OllamaInferenceBackend(num_thread="auto", keep_alive=...)` and `generate(stop=..., system=...)`.
- `RuntimeConfig(provenance_window=N)`: fold old provenance into a hash chain so `observe()` cost stays flat with agent age (it was linear: every transition hashed the full history). Digests of never-folded states are unchanged. Inverted line index for `lines_for` (0.1 ms at 10k lines vs 30 ms scan); `step(retrieval_query=...)`.
- v13 (research/RESEARCH_BENCHMARK_V13.md): `retrieve_lines` through the runtime on 100/1,000/3,000-line histories, 1.5b and 7b. Confirmed at 100 lines on unreadable phrasing (p<0.001); not a reliable gain at 1,000+ lines (7b slightly worse on known phrasing, n.s.). CUSUM change detector for the dual-process test: inconclusive.
- `RuntimeConfig(retrieve_lines=k)` / `NSARuntime.lines_for`: add the k most similar raw observations to the memory prompt. Memory + lines scored 0.92 / 0.79 (known / held-out phrasings, 1.5b) vs routed memory alone 0.79 / 0.56
  and equals the transcript on held-out wording at a constant ~260-token prompt (research/RESEARCH_BENCHMARK_V10.md). Off by default.
- `HybridFactExtractor(per_line=True, repair_keys=True)`: one model call per leftover line and vocabulary-anchored key repair (small precision/recall gains; frozen-set recall still 0.21-0.35 for every extractor and model size).
- Model-call gating in `NSARuntime.step`: `RuntimeConfig(abstain_text=..., reuse_familiar_answers=True, require_full_key_match=True)` (all off by default). Abstain without a model call when
  no memory key matches; reuse a grounded earlier answer when the retrieved memory state is unchanged and the question is familiar; both after policy enforcement. 2.2x less time, 51 % fewer calls,
  no fabrication, 0 stale reuse on a re-asked question stream (research/RESEARCH_BENCHMARK_V12.md). `step(remember_prompt=False)` skips fact extraction of the prompt itself.
- `SpanFactExtractor` / `HybridFactExtractor(span=True)`: model-free span extraction with a vocabulary learned online (small, inconsistent gain on fresh phrasings; off by default).
- `OllamaInferenceBackend.generate(num_thread=...)` and `NSA_NUM_THREAD`: all cores gave 1.45x median prefill (12/12 paired comparisons) on the measured 6-core machine; flash attention and a q8 KV cache gave no gain.
- `RuntimeConfig(route_noisy_updates=True)` / `nsa.memory.routing.route_fact`: extracted facts are routed against the memory's current value for the key
  (ignore restatements, hold a near-duplicate value without an update cue until observed twice, write everything else; explicit update cues always
  supersede). On a noisy stream: 1.00 correct / 0 typo corruption (rule extractor, known phrasings) and 0.53 -> 0.75 correct (hybrid 1.5b, held-out).
- `nsa.organic.NoveltyGate` (needs NumPy) and `NSARuntime(novelty_gate=...)` / `RuntimeConfig(novelty_write_threshold=...)`: a fixed-size
  familiarity memory scores each observed line; with a threshold only novel lines reach the fact extractor (selective storage). Opt-in; default
  unchanged. Halves extractor work on a noisy stream but drops genuine updates; routing (above) is the accurate mechanism (research/RESEARCH_BENCHMARK_V10.md).
- Fact extraction (`nsa/memory/extract.py`): `RuleFactExtractor`, `LLMFactExtractor`, `NSARuntime(extractor=...)`.
  `observe()` writes the extracted facts to canonical memory with the observation's integrity label, so untrusted
  sources hit the memory gate automatically; `TemporalMemoryStore.keys()`, `NSARuntime.memory_keys_for()` and
  `step(auto_memory=True)` retrieve by token overlap with a natural-language question.
- Signed ingress (`nsa/ingress.py`): `IngressAuthority.seal()/verify()` bind source, integrity label and content
  digest under HMAC-SHA256 (nonce, expiry, replay protection). `RuntimeConfig.require_signed_ingress` makes the
  runtime accept a TRUSTED label only from a verified envelope (`observe(envelope=)`, `remember(envelope=)`);
  everything else degrades to UNTRUSTED, never upgrades. Default unchanged.
- Integrity/taint tracking in the agent runtime (`nsa/taint.py`): `CognitiveInputEvent.integrity`,
  `RuntimeConfig.untrusted_sources`, `observe(integrity=...)`, `NSARuntime.context_integrity()` and
  `NSARuntime.authorize_tool()` (typed `SecurityDecision`; unknown tool / missing capability → DENY; side-effect tool in a
  tainted context with a sink argument lacking trusted origin → REQUIRE_APPROVAL). Default config is unchanged.
  Benchmark: `research/RESEARCH_BENCHMARK_V6.md`.
- Integrity-gated canonical memory: `TemporalMemoryStore.remember(integrity=...)` /
  `NSARuntime.remember(integrity=...)`. An `UNTRUSTED` write cannot supersede a `TRUSTED` value; it is
  quarantined (`TemporalMemoryStore.quarantined()`) and never retrievable. Default `TRUSTED` (unchanged behaviour).
  Benchmark: `research/RESEARCH_BENCHMARK_V5.md`.
- `RuntimeConfig.include_history_in_prompt` (default `None`, follows
  `include_state_in_prompt`): lets a "history only" control see the same window as
  the state-bearing prompt without the state text.
- `OllamaInferenceBackend.generate(num_ctx=...)`: explicit context size, identical
  across calls (previously derived from prompt length / whether state was passed).
- `TemporalMemoryStore.versions()`, `.current()` and `.conflicts()`; versions record
  `reasserts_version` / `overrides_update` when a later write restores a superseded
  value or overrides an explicit update (last-write-wins is unchanged, but is no
  longer silent).
- `experiments/research_common` (unique-key episodes, strict/lenient grading, fixed
  decoding wrapper, Wilson / McNemar / Holm) and benchmark versions v1.2, v2.2, v3.1
  and v4.2. See `research/BENCHMARK_VALIDITY.md`.
- CI lint step (`ruff --select F821,E9`).

### Changed

- `TemporalMemoryStore.render(mode="history")` no longer appends `CURRENT_VALUE=` (opt back in with
  `include_current=True`): it made a 1.5B model answer the current value to "what was the previous value".
- Added `RuntimeConfig.include_history_with_memory` (default `True`, unchanged behaviour).
- Prompt construction: the state header, `RECENT_OBSERVATIONS` and `USER_INPUT` are
  assembled consistently, the in-flight input is no longer duplicated in history,
  and the state's `provenance.sources` is bounded (last 5 plus `source_count`) so the
  prompt does not grow with every observation.
- `TemporalMemoryStore` keeps an incremental per-key index instead of rescanning the
  whole store on every lookup; `MemoryStore` tracks ids incrementally.
- Dashboard: bearer token held in `sessionStorage`, CSP / `X-Frame-Options` headers,
  HTML-escaped rendering.

### Fixed

- `NSARuntime.memory_keys_for`: tolerates one-character typos in words of 4+ letters; new opt-in `top_only`, `reject_ambiguous` and `RuntimeConfig.require_full_key_match` stop a question about an
  unknown entity from silently answering about another one (partial-match ties were broken alphabetically). The default keeps returning up to `memory_limit` candidate keys: making top-only/reject the
  default lowered routed-memory answer accuracy on noisy streams (6 vs 2 and 6 vs 1 discordant questions on the same seeds, not significant), so it was reverted.
- `RuleFactExtractor`: filler lead-ins ("just to confirm,") no longer leak into the memory key; "is still X" is parsed.
- `auto_checkpoint` wrote a format that `load_state` could not read; it now uses `save()`.
- A backend raising `TypeError` was retried without `state`, calling the model twice.
- Missing `Mapping` import in `nsa.runtime.inference.ollama`.
- Consolidation no longer feeds action ids into the predictor.
- Removed four stray workflow files from the repository root.
- Research benchmarks v1–v4 had validity problems (key-pool wraparound, unequal
  decoding, an invalid v1 control, byte-identical v2 memory conditions, hard-coded
  stale metric). Pre-fix results are legacy; see `research/BENCHMARK_VALIDITY.md`.

## [0.7.0] - 2026-10-06

### Added

- **Real-Time Cognitive Visualization Dashboard**:
  - Embedded real-time web dashboard accessible at `/dashboard`, `/ui`, and `/visualize`.
  - Visualizes System 1 continuous heartbeat, decision log probability distribution, 4-D CCE latent thought-drift bars, epistemic confidence/uncertainty, live sensory ingress log, and active memory items.
  - Interactive sensory injection console directly hitting `/api/cce/sensor` without needing external curl/REST tools.
- **Cognitive Server Memory Endpoint**:
  - Added `/api/memory` endpoint exposing the active working and episodic memory items from `MemoryStore`.
- **System 1 Batched Evaluation**:
  - Added `_batch_choice_log_probabilities()` in `FrozenCausalLMLogitBackend`, batching all candidate decision completions into a single unified forward pass instead of running $N$ sequential passes, eliminating CPU saturation on multi-option turns.
- **ChatML Prompt Formatting & Generation Guardrails**:
  - Chat turns now format using native ChatML `<|im_start|>{role}\n{content}<|im_end|>\n<|im_start|>assistant\n`.
  - Registered `<|im_end|>` (151645), `<|endoftext|>` (151643), and `</s>` explicitly in `eos_token_id` to prevent runaway text generation and prompt loops on instruction-tuned models.
- **Fast-Path Conversation Titling**:
  - Added title generation detection for OpenWebUI and OpenAI-compatible clients with immediate fast-path resolution (instant 5ms resolution for basic greetings, lightweight 0.5B System 1 routing for conversation titles), eliminating 18s+ CPU queue delays on initial chat turns.
- **Multi-Thread Generator Thread Safety**:
  - Added serialization lock (`_gen_lock`) to `PyTorchTransformersBackend.generate()` to prevent concurrent PyTorch thread contention and race conditions when chat and background requests arrive simultaneously.
- **Canonical State Persistence and Schema Migration**:
  - Added lossless serialization, trace snapshot, and schema migration APIs (`dumps_state`, `dumps_trace_record`, `migrate_canonical_state`).
- **Windows Host Launcher**:
  - Added `run.bat` (and Windows desktop launcher `NSA-Server.bat`) with automatic WSL2 IP detection and browser launch.

### Changed

- Default System 1 model updated to `Qwen/Qwen2.5-0.5B-Instruct` (down from 1.5B) for low-overhead local edge inference.
- Default System 1 cognitive heartbeat interval changed to 2.0s (up from 1.0s) to balance continuous attentional awareness with thermal and CPU efficiency.
- Default cognitive proxy server port unified to `8000` to avoid collisions with native host Ollama instances (`11434`).
- Compact cognitive governance footer badge formatted to cleanly reflect CCE wall-clock elapsed time without multi-paragraph chat disruption.

## [0.6.0] - 2026-09-22

### Breaking

- `CapabilityConstraintEvaluator` now defaults to `strict=True`: a capability
  constraint key it doesn't recognise (e.g. a typo like `max_rsik`) is now
  rejected instead of silently ignored. Pass `strict=False` to restore the
  old tolerant behaviour.
- `NSAPolicy.from_mapping()` now raises `ValueError` on a malformed policy
  document (a bare string where a list was required, an unknown top-level
  key now *warns*, a `prohibited` rule missing `category`, etc.) instead of
  silently loading a policy that is quietly weaker than the document says.
- `ImmutableSafetyKernel.evaluate_transition()` no longer accepts
  `valid_capability_supplied`. Nothing in the codebase ever passed it, and
  it let a caller assert "a capability was already verified upstream" with
  no actual verification. Use a real `supplied_capability` instead.
- The `ml`, `ml-residency` and `research` optional dependency groups now
  require `torch>=2.5.0` (previously `>=2.0.0`, sometimes with `<2.5.0`, an
  invalid combination against `transformers>=5`, which silently disables
  its PyTorch backend below torch 2.5).
- `nsa.server.proxy` (the OpenAI/Ollama-compatible HTTP server) no longer
  sends `Access-Control-Allow-Origin: *`. It now only ever echoes a loopback
  origin or one listed in `NSA_CORS_ORIGINS`. Set `NSA_API_TOKEN` to require
  `Authorization: Bearer <token>` on every request; unset keeps the
  previous open-by-default behaviour. See `docs/ollama_policy_server.md`.
- `PyTorchTransformersBackend`'s `trust_remote_code` now defaults to
  `False` (previously always `True`, executing code shipped in a model
  repository unconditionally).

### Added

- `nsa.semantic_classifier.ZeroShotSemanticClassifier`: a pretrained
  zero-shot `PolicyClassifier` (paraphrase backstop to
  `KeywordClassifier`'s exact substring matching), plus `HybridClassifier`
  to combine classifiers and `PolicyCompiler.compile_semantic(policy)` to
  wire them together. Requires the `ml` extra. See `docs/policy_interface.md`.
- `nsa.residency`: a neural virtual-memory subsystem (region-level weight
  placement, prediction and NVMe/page-cache prefetch for
  Accelerate-disk-offloaded models). Experimental; see
  `docs/NEURAL_RESIDENCY.md` and `docs/ACTIVE_RESIDENCY.md` for what is and
  isn't demonstrated on real hardware.
- `nsa.residency.page_cache.PageCacheProbe`: real OS page-cache residency
  checks via `mincore(2)`, used to avoid re-reading already-cached weight
  bytes during prefetch.
- Renewable capabilities: a token minted with a `max_calls` constraint is
  no longer burned on first use; it stays valid (subject to expiry and its
  own rate limit) across repeated calls. A token without `max_calls` is
  unaffected and stays one-shot.
- `NSA_API_TOKEN`, `NSA_CORS_ORIGINS`, `NSA_MAX_BODY_BYTES` environment
  variables for `nsa.server.proxy`.
- `CCECheckpointManager`/`nsa.runtime.cce_checkpoint.validate_checkpoint_id`:
  checkpoint ids are validated against a bounded charset before being used
  in a file path.
- `CapabilityAuthority.ephemeral()`: a fresh per-process random secret,
  used as the library default instead of the public, hardcoded demo
  secret. Constructing `CapabilityAuthority()` directly now warns.

### Fixed

- `nsa.algebra` (and therefore `import nsa`) no longer imports PyTorch at
  module load time; tensor helpers load it lazily on first use.
- A capability token covering more than one required capability was
  consumed/reserved once per requirement instead of once, so it always
  failed on the second requirement. Fixed in both the sync and async
  transaction engines.
- A cancelled async effect (`asyncio.CancelledError`) used to leave its
  capability reservation permanently held. Reservations are now released
  on any `BaseException`, not just `Exception`.
- `state_digest()`/`dumps_state()` depended on Python's per-process hash
  seed whenever semantic state contained a `set`, so the same canonical
  state could hash differently across restarts, breaking journal/
  checkpoint integrity verification. Sets are now serialised in sorted
  order.
- `ContinuousCognitiveEngine.tick()` could silently discard a `set_state()`
  call (e.g. a checkpoint restore) that landed while a transition was in
  flight. `stop(timeout=...)` that timed out while the loop thread was
  still running could let `start()` spawn a second loop thread.
- `StateCheckpointStore.save()` and `CCECheckpointManager`'s atomic writer
  used a shared, non-unique temp file name and could leave orphaned temp
  files behind on failure.
- `TwoPhaseExecutor.commit()`'s `return` inside a `finally` block silently
  discarded any exception raised by `abort()`, including
  `KeyboardInterrupt`/`SystemExit`.
- `PolicyEngine.evaluate()` returned on the first matched category, so an
  earlier `escalate` category could mask a later `deny`. The most
  restrictive outcome across every matched category now wins.
  `unknown_policy` is now actually applied to categories the policy
  doesn't describe (previously dead configuration).
- `KeywordClassifier` now normalises Unicode width/case/invisible format
  characters and whitespace before matching, closing a trivial evasion
  (full-width letters, a zero-width joiner mid-word, a pattern split
  across a newline instead of a space).
- `/api/cce/checkpoint` accepted a client-supplied `checkpoint_id`
  containing path separators, allowing a write outside the checkpoint
  directory.
- Residency: prefetch scoring could never reach its own threshold in the
  common case (no semantic-tag evidence was scored as "irrelevant" rather
  than "unknown"); the prefetcher only understood one of several real
  Accelerate offload index formats; the residency cache double-counted a
  region moved between tiers and could silently evict its own contents on
  an oversize entry; `ActiveResidencyController.prefetch_async()` could
  deadlock when a prefetch future completed instantly.
- Residency prefetch overhead: measured and fixed across three iterations
  (naive re-read, mincore-per-call, mincore-with-cached-mmap-and-
  scheduling-precheck). See `docs/ACTIVE_RESIDENCY.md` for the numbers.
