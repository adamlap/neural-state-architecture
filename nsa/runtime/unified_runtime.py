"""Unified cognitive runtime: model proposals, persistent state and governed actions.

The model is a replaceable cognition provider. It receives a snapshot and returns
proposals; only this runtime commits cognitive state, and only an injected
authorizer plus executor can produce external effects. Semantic content never
creates capabilities or changes authority.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import time
from math import isfinite
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Hashable, Mapping, Protocol, Sequence

from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.latent_state import LatentState
from nsa.cognition.trends import Trend, observe
from nsa.cognition.model import CognitiveContext, CognitiveModel, CognitiveProposal
from nsa.cognition.tools import ToolRegistry
from nsa.core.audit import AuditLog
from nsa.runtime.anticipation import (
    AnticipationAssessment, AnticipationState, AnticipatoryController,
)
from nsa.runtime.allocation import (
    AllocationInputs, CognitiveAllocator, DecisionRecord, Depth, StrategyPerformance,
)
from nsa.runtime.focus import CognitiveFocus, need_key
from nsa.runtime.past_events import MAX_SHOWN, PastEvent, describe, relevant, remember
from nsa.runtime.retrieval import MemoryRetriever, observation_text
from nsa.runtime.seeking import InformationSeeker
from nsa.runtime.state_contracts import (
    MemoryRecord, MemoryValidation, PredictionOutcome,
    WorkspaceSnapshot,
)


class ActionAuthorizer(Protocol):
    """Trusted policy boundary; model-provided rationale is never authority."""

    def authorize(self, state: "CognitiveRuntimeState", action: ActionCandidate) -> bool: ...


class ActionExecutor(Protocol):
    """An explicitly injected effect boundary."""

    async def execute(self, action: ActionCandidate) -> Any: ...


class DenyActions:
    """Safe default: cognition works, but no external action is authorized."""

    def authorize(self, state: "CognitiveRuntimeState", action: ActionCandidate) -> bool:
        return False


_DEFAULT: Any = object()  # tells "not given" from an explicit None


@dataclass(frozen=True, slots=True)
class RuntimeSelfModel:
    """Runtime-derived model of NSA's own provider, capabilities and constraints."""

    model_id: str = "unconfigured"
    available_capabilities: tuple[str, ...] = ()
    known_limits: tuple[str, ...] = (
        "model output is a proposal, not authority",
        "model-generated beliefs are not verified memory",
        "external effects require an independent authorizer and executor",
    )
    confidence: float = 0.0
    uncertainty: float = 1.0
    state_revision: int = 0
    predictive_reliability: float | None = None
    resolved_prediction_count: int = 0
    regional_predictive_reliability: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class PredictionCalibration:
    """Runtime-owned summary of prediction errors observed in the environment.

    Reliability is a bounded transform of mean error (1 / (1 + mean_error)),
    not a probability that the next prediction will be correct. Raw errors are
    retained so callers can choose a domain-specific interpretation.
    """

    resolved_count: int = 0
    mean_error: float | None = None
    recent_error: float | None = None
    reliability: float | None = None
    last_observed_at: float | None = None

    def observe(self, error: float, observed_at: float, *, alpha: float = 0.2) -> "PredictionCalibration":
        if not isfinite(error) or error < 0.0:
            raise ValueError("prediction error must be finite and non-negative")
        if not isfinite(observed_at):
            raise ValueError("observed_at must be finite")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        count = self.resolved_count + 1
        mean = error if self.mean_error is None else self.mean_error + (error - self.mean_error) / count
        recent = error if self.recent_error is None else alpha * error + (1.0 - alpha) * self.recent_error
        return PredictionCalibration(
            resolved_count=count,
            mean_error=mean,
            recent_error=recent,
            reliability=1.0 / (1.0 + mean),
            last_observed_at=observed_at,
        )


@dataclass(frozen=True, slots=True)
class CognitiveRuntimeState:
    """One coherent, versioned snapshot of the runtime's cognitive workspace."""

    revision: int = 0
    active_task: str = "cognition"
    observations: tuple[Any, ...] = ()
    beliefs: tuple[Mapping[str, Any], ...] = ()
    predictions: tuple[Prediction, ...] = ()
    prediction_errors: tuple[Mapping[str, Any], ...] = ()
    prediction_outcomes: tuple[PredictionOutcome, ...] = ()
    prediction_calibration: PredictionCalibration = field(default_factory=PredictionCalibration)
    regional_prediction_calibration: tuple[tuple[str, PredictionCalibration], ...] = ()
    information_needs: tuple[Any, ...] = ()
    goals: tuple[Mapping[str, Any], ...] = ()
    memory: tuple[MemoryRecord, ...] = ()
    workspace: WorkspaceSnapshot = field(
        default_factory=lambda: WorkspaceSnapshot(revision=0, updated_at=0.0)
    )
    self_model: RuntimeSelfModel = field(default_factory=RuntimeSelfModel)
    anticipation_state: AnticipationState = field(default_factory=AnticipationState)
    anticipation: AnticipationAssessment | None = None
    last_action_id: str | None = None
    last_action_result: Any = None
    model_confidence: float = 0.0
    uncertainty: float = 1.0
    cycle_count: int = 0
    sought_needs: tuple[tuple[str, int], ...] = ()
    decisions: tuple[DecisionRecord, ...] = ()
    decision_count: int = 0
    fast_performance: StrategyPerformance = field(
        default_factory=lambda: StrategyPerformance(Depth.FAST)
    )
    deep_performance: StrategyPerformance = field(
        default_factory=lambda: StrategyPerformance(Depth.DEEP)
    )
    agreed_performance: StrategyPerformance = field(
        default_factory=lambda: StrategyPerformance(Depth.FAST)
    )
    latent: LatentState | None = None
    trends: tuple[Trend, ...] = ()
    pending_appraisals: tuple[tuple[int, Any], ...] = ()
    pending_retrieval: tuple[tuple[int, int], ...] = ()
    past_events: tuple[PastEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class CognitiveRuntimeStep:
    """Auditable outcome of one model -> state -> governance cycle."""

    revision_before: int
    revision_after: int
    proposal: CognitiveProposal
    selected_action: ActionCandidate | None
    action_authorized: bool
    action_executed: bool
    action_result: Any = None
    action_error: str | None = None
    decision: DecisionRecord | None = None
    retrieved_memory_ids: tuple[str, ...] = ()
    sought_question: str | None = None
    supported: bool | None = None
    anticipation: AnticipationAssessment | None = None
    evidence_useful: bool | None = None


class UnifiedCognitiveRuntime:
    """A model-independent cognitive loop owned by NSA.

    Each step:
      1. Gives the model a detached view of state, observations and tool specs.
      2. Receives a typed proposal (beliefs, predictions, needs, goals, actions).
      3. Commits only soft cognitive data to a new versioned state snapshot.
      4. Selects at most one action and asks an independent authorizer.
      5. Executes only when both authorizer and executor are explicitly supplied.

    The default runtime can think, maintain state and identify information gaps,
    but cannot perform external effects. It serializes steps so concurrent callers
    cannot overwrite one another's cognitive transitions.

    With an ``allocator``, each step first chooses a reasoning depth, passes it as
    ``context.metadata["depth"]``, calls ``deep_model`` (if given) for deep
    steps, and records the decision, its cost and later prediction errors.

    ``agreement`` maps a proposal to the answer it gives. When set, the fast
    model is sampled twice (``context.metadata["sample"]`` 0 and 1) and the
    allocator learns whether the answers differ; a fast step commits sample 0.
    With ``short_circuit_agreement``, a missing first key counts as disagreement
    without sampling again. Use only when samples are independent.

    With a ``focus`` policy, repeated goals and needs are merged, finished or
    stale ones retired, and the model is shown only the highest ranked.

    Three parts are on by default because they measured as helpful; pass ``None`` to
    turn one off. See ``docs/DEFAULTS.md``.

    * ``retriever`` shows the model only the memories relevant to the current task,
      goals, needs and new text observations, or all of them if none clearly match.
      Observations beyond ``max_observations`` stay as ``state.past_events``, identical
      ones once with a count, and the model is shown the few that match.
    * ``focus`` merges repeated goals and needs, and shows the few that matter most.
    * ``appraiser`` is the model's own ``judge`` method, if it has one (below).

    ``evidence`` is ``(proposal, observations) -> bool | None``. False means the
    proposal's answer is unsupported: its beliefs and predictions are not
    committed, and ``step.supported`` tells the caller not to use it.
    ``AnswerInResults`` in ``nsa.runtime.grounding`` is a ready-made one. A check with a
    ``for_task(task)`` method is asked for the function to use on each task.

    A model may return ``latent``, vectors it wants back on its next step as
    ``context.state.latent``. A rejected answer leaves it unchanged. Forgetting
    anything clears it, because vectors cannot be searched for what was forgotten.

    ``appraiser`` judges observations: it takes a tuple of new ones and returns, for
    each, a mapping of signal name to a number in [-1, 1]. Every observation is
    judged once. The runtime keeps two running averages of each signal, adds the
    model's own ``confidence``, and shows them as ``context.metadata["trends"]``
    next to ``surprise``, its average prediction error. Forgetting anything clears
    them, because an average cannot give back what one observation added.

    With a ``seeker``, a step whose model proposed no action may instead request
    evidence for one information need, subject to the same authorizer.
    """

    def __init__(
        self,
        model: CognitiveModel,
        *,
        tools: ToolRegistry | None = None,
        authorizer: ActionAuthorizer | None = None,
        executor: ActionExecutor | None = None,
        initial_state: CognitiveRuntimeState | None = None,
        max_observations: int = 128,
        max_beliefs: int = 512,
        max_predictions: int = 256,
        max_memory: int = 512,
        max_information_needs: int = 128,
        max_goals: int = 128,
        max_latent_values: int = 1_048_576,
        max_past_events: int = 2048,
        clock=time.time,
        allocator: CognitiveAllocator | None = None,
        deep_model: CognitiveModel | None = None,
        agreement: Callable[[CognitiveProposal], Hashable] | None = None,
        short_circuit_agreement: bool = False,
        max_decisions: int = 256,
        timer=time.perf_counter,
        focus: CognitiveFocus | None = _DEFAULT,
        retriever: MemoryRetriever | None = _DEFAULT,
        seeker: InformationSeeker | None = None,
        anticipator: AnticipatoryController | None = None,
        evidence: Callable[[CognitiveProposal, tuple[Any, ...]], bool | None] | None = None,
        evidence_evaluator: Callable[[str, Any], bool | None | Awaitable[bool | None]] | None = None,
        audit: AuditLog | None = None,
        appraiser: Callable[[tuple[Any, ...]], Sequence[Mapping[str, float]] | Awaitable] | None = _DEFAULT,
    ) -> None:
        limits = (max_observations, max_beliefs, max_predictions, max_memory, max_information_needs, max_goals, max_decisions)
        if type(max_latent_values) is not int or max_latent_values < 1:
            raise ValueError("max_latent_values must be a positive integer")
        self._max_latent_values = max_latent_values
        if type(max_past_events) is not int or max_past_events < 0:
            raise ValueError("max_past_events must be a non-negative integer")
        self._max_past_events = max_past_events
        self._forgets = 0  # lets a step notice that content was withdrawn meanwhile
        if any(not isinstance(value, int) or value < 1 for value in limits):
            raise ValueError("runtime retention limits must be positive integers")
        if deep_model is not None and allocator is None:
            raise ValueError("deep_model requires an allocator")
        if agreement is not None and allocator is None:
            raise ValueError("agreement requires an allocator")
        if short_circuit_agreement and agreement is None:
            raise ValueError("short_circuit_agreement requires agreement")
        self.short_circuit_agreement = short_circuit_agreement
        self.agreement = agreement
        self.model = model
        self.allocator = allocator
        self.deep_model = deep_model
        self._timer = timer
        self.focus = CognitiveFocus() if focus is _DEFAULT else focus
        self.retriever = MemoryRetriever(fallback=True) if retriever is _DEFAULT else retriever
        # Past events have their own places, so that they never crowd out memory.
        self._event_search = replace(
            self.retriever, max_records=MAX_SHOWN, fallback=False, max_content_tokens=None, count_tokens=None,
        ) if type(self.retriever) is MemoryRetriever and max_past_events else None
        self.seeker = seeker
        self.anticipator = anticipator
        self.evidence = evidence
        self.appraiser = getattr(model, "judge", None) if appraiser is _DEFAULT else appraiser
        # Optional independent evaluator for information returned by a governed tool.
        # Its result never grants tool authority or marks memory verified.
        self.evidence_evaluator = evidence_evaluator
        # Every authorization is recorded; pass a log with a path to keep it.
        self.audit = audit if audit is not None else AuditLog()
        self.tools = tools or ToolRegistry()
        self.authorizer = authorizer or DenyActions()
        self.executor = executor
        self._state = copy.deepcopy(initial_state or CognitiveRuntimeState())
        if initial_state is None:
            self._state = replace(
                self._state,
                self_model=RuntimeSelfModel(
                    model_id=f"{model.__class__.__module__}.{model.__class__.__qualname__}",
                    available_capabilities=tuple(sorted({tool.capability for tool in self.tools.all()})),
                ),
            )
        self._limits = limits
        self._clock = clock
        # _step_lock orders cognitive cycles; _lock guards state and is not held
        # while a model is thinking, so evidence can still be recorded.
        self._step_lock = asyncio.Lock()
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CognitiveRuntimeState:
        """Return a detached snapshot; callers cannot mutate runtime-owned state."""
        return copy.deepcopy(self._state)

    async def add_observation(self, observation: Any) -> CognitiveRuntimeState:
        """Append an observation without granting it authority or verified status."""
        await self._append_observation(observation)
        return self.state

    async def _append_observation(self, observation: Any) -> None:
        if observation is None:
            raise ValueError("observation must not be None")
        async with self._lock:
            current = self._state
            observation = copy.deepcopy(observation)
            observations = (current.observations + (observation,))[-self._limits[0]:]
            pending = current.pending_appraisals
            if self.appraiser is not None:
                pending = (pending + ((current.revision + 1, observation),))[-self._limits[0]:]
            offset = len(current.observations) + 1 - len(observations)
            positions = tuple((revision, index - offset) for revision, index in current.pending_retrieval
                              if index >= offset)
            self._state = self._replace(
                current, observations=observations, pending_appraisals=pending,
                past_events=self._keep(current, current.observations[:offset]),
                pending_retrieval=positions + ((current.revision + 1, len(observations) - 1),),
            )

    async def step(
        self,
        task: str | None = None,
        *,
        observations: Sequence[Any] = (),
        system: str | None = None,
        context_metadata: Mapping[str, Any] | None = None,
    ) -> CognitiveRuntimeStep:
        """Run one serialized cognitive cycle and commit its governed transition.

        The model reasons over the state as it was when the step began. Anything
        recorded meanwhile is kept and is visible to the next step.
        """
        async with self._step_lock:
            async with self._lock:
                before, forgets = self._state, self._forgets
                waiting = tuple(value for _, value in before.pending_appraisals)
            incoming = tuple(copy.deepcopy(tuple(observations)))
            available = (before.observations + incoming)[-self._limits[0]:]
            active_task = task or before.active_task
            depth, reason, inputs = None, "", None
            metadata = {"state_revision": before.revision}
            if context_metadata:
                metadata["runtime_context"] = copy.deepcopy(dict(context_metadata))
            anticipation_state = before.anticipation_state
            anticipation = None
            if self.anticipator is not None:
                anticipation_input = (
                    before if before.active_task == active_task
                    else replace(before, active_task=active_task)
                )
                anticipation_state, anticipation = self.anticipator.assess(
                    anticipation_input, before.anticipation_state,
                )
                metadata["anticipation"] = anticipation.to_context()
            judgements = await self._judge(waiting + incoming)
            model = self.model
            retriever = self.retriever
            visible = copy.deepcopy(replace(before, memory=(), past_events=(), anticipation_state=AnticipationState()))
            if retriever is None:
                visible = replace(visible, memory=before.memory)
            if self.appraiser is not None:
                visible = replace(visible, trends=observe(before.trends, judgements))
                metadata["trends"] = self._describe_trends(visible)
            if self.anticipator is not None:
                visible = replace(visible, anticipation=anticipation)
            if self.focus is not None:
                visible = replace(
                    visible,
                    goals=self.focus.select_goals(visible.goals),
                    information_needs=self.focus.select_needs(visible.information_needs),
                )
            if self.focus is not None and visible.goals:
                # Ranking is arithmetic; do not ask a model to redo it.
                metadata["current_goal"] = copy.deepcopy(dict(visible.goals[0]))
            retrieved_ids: tuple[str, ...] = ()
            if retriever is not None:
                query = [active_task]
                query += [need.question for need in visible.information_needs]
                query += [str(goal.get("goal", "")) for goal in visible.goals]
                query += [observation_text(before.observations[index])
                          for _, index in before.pending_retrieval]
                query += [observation_text(item) for item in incoming]
                # An embedder may be slow; keep the event loop free for intake.
                source = before.memory
                if type(retriever) is not MemoryRetriever or retriever.embed is not None or retriever.count_tokens is not None:
                    source = copy.deepcopy(source)
                records = await asyncio.to_thread(
                    retriever.retrieve, source, query, float(self._clock()),
                )
                visible = replace(visible, memory=records)
                retrieved_ids = tuple(record.record_id for record in records)
                if self._event_search is not None and before.past_events:
                    shown = await asyncio.to_thread(relevant, before.past_events, self._event_search, query)
                    visible = replace(visible, past_events=self._within_budget(shown, records))
                metadata["retrieved_memory_ids"] = retrieved_ids
            def make_context(extra: Mapping[str, Any]) -> CognitiveContext:
                return CognitiveContext(
                    state=copy.deepcopy(visible),
                    observations=copy.deepcopy(available),
                    tools=copy.deepcopy(self.tools.all()),
                    system=system,
                    task=active_task,
                    metadata={**metadata, **extra},
                )

            started = self._timer()
            proposal = None
            disagreement = first = None
            if self.allocator is not None:
                if self.agreement is not None or getattr(self.allocator, "asks_fast_first", False):
                    first = await self._propose(self.model, make_context({"depth": Depth.FAST.value, "sample": 0}))
                if self.agreement is not None:
                    answer = self.agreement(first)
                    if answer is None and self.short_circuit_agreement:
                        disagreement = 1.0
                    else:
                        second = await self._propose(self.model, make_context({"depth": Depth.FAST.value, "sample": 1}))
                        disagreement = float(answer is None or answer != self.agreement(second))
                previous_urgency = before.decisions[-1].proposed_urgency if before.decisions else 0.0
                if before.information_needs:
                    previous_urgency = max(
                        previous_urgency,
                        max((float(getattr(need, "urgency", 0.0)) for need in before.information_needs), default=0.0),
                    )
                if anticipation is not None and anticipation.anomalous:
                    previous_urgency = max(previous_urgency, 0.7 + 0.3 * anticipation.divergence_score)
                allocation_uncertainty = max(
                    before.uncertainty,
                    anticipation.divergence_score if anticipation is not None else 0.0,
                )
                inputs = AllocationInputs(
                    uncertainty=allocation_uncertainty,
                    need_urgency=previous_urgency,
                    decision_count=before.decision_count,
                    fast=before.fast_performance,
                    deep=before.deep_performance,
                    disagreement=disagreement,
                    agreed=before.agreed_performance,
                    previous_unsupported=bool(before.decisions) and before.decisions[-1].supported is False,
                    fast_confidence=first.confidence if first is not None else None,
                )
                depth, reason = self.allocator.decide(inputs)
                depth = Depth(depth)
                metadata["depth"] = depth.value
                if depth is Depth.DEEP and self.deep_model is not None:
                    model = self.deep_model
                elif depth is Depth.FAST and first is not None:
                    proposal = first
            if proposal is None:
                proposal = await self._propose(model, make_context({}))
            cost_seconds = max(0.0, self._timer() - started)
            if proposal.latent is not None and proposal.latent.size > self._max_latent_values:
                raise ValueError("proposed latent state exceeds max_latent_values")

            def transition(current: CognitiveRuntimeState):
                """The state this cycle produces on top of ``current``, before any action."""
                available = (current.observations + incoming)[-self._limits[0]:]
                now = float(self._clock())
                rejected = supported is False
                claimed_beliefs = () if rejected else tuple(copy.deepcopy(proposal.belief_updates))
                claimed_predictions = () if rejected else tuple(proposal.predictions)
                if rejected:
                    available = (available + ({
                        "kind": "rejected_answer",
                        "text": "an answer was rejected because no evidence supports it",
                    },))[-self._limits[0]:]
                confidence = 0.0 if rejected else proposal.confidence
                trends = current.trends
                if self.appraiser is not None and self._forgets == forgets:
                    # Zero means the model stated no confidence, unless it was overruled.
                    own = ({"confidence": confidence},) if confidence or rejected else ()
                    trends = observe(trends, judgements + own)
                beliefs = (current.beliefs + claimed_beliefs)[-self._limits[1]:]
                predictions = (current.predictions + claimed_predictions)[-self._limits[2]:]
                prediction_errors = (current.prediction_errors + tuple(copy.deepcopy(proposal.prediction_errors)))[-self._limits[2]:]
                cycle = current.cycle_count + 1
                raised = tuple(copy.deepcopy(proposal.information_needs))
                if anticipation is not None and anticipation.information_need is not None:
                    raised += (copy.deepcopy(anticipation.information_need),)
                updates = tuple(copy.deepcopy(proposal.goal_updates))
                if self.focus is None:
                    needs = current.information_needs + raised
                    if anticipation is not None and anticipation.information_need is not None:
                        key = need_key(anticipation.information_need.question)
                        needs = tuple(
                            existing for existing in needs
                            if need_key(existing.question) != key
                        ) + (anticipation.information_need,)
                    goals = current.goals + updates
                else:
                    needs = self.focus.merge_needs(current.information_needs, raised, cycle)
                    goals = self.focus.merge_goals(current.goals, updates)
                needs, goals = needs[-self._limits[4]:], goals[-self._limits[5]:]
                workspace = WorkspaceSnapshot(
                    revision=current.workspace.revision + 1,
                    updated_at=now,
                    active_task=active_task,
                    selected_signal_ids=current.workspace.selected_signal_ids,
                    expires_at=current.workspace.expires_at if current.workspace.expires_at is not None and current.workspace.expires_at >= now else None,
                )
                next_state = CognitiveRuntimeState(
                    revision=current.revision + 1,
                    active_task=active_task,
                    observations=available,
                    beliefs=beliefs,
                    predictions=predictions,
                    prediction_errors=prediction_errors,
                    prediction_outcomes=current.prediction_outcomes[-self._limits[2]:],
                    prediction_calibration=current.prediction_calibration,
                    regional_prediction_calibration=current.regional_prediction_calibration,
                    information_needs=needs,
                    goals=goals,
                    memory=current.memory,
                    cycle_count=cycle,
                    sought_needs=current.sought_needs,
                    decisions=current.decisions,
                    decision_count=current.decision_count,
                    fast_performance=current.fast_performance,
                    deep_performance=current.deep_performance,
                    agreed_performance=current.agreed_performance,
                    latent=(
                        current.latent
                        if rejected or proposal.latent is None or self._forgets != forgets
                        else proposal.latent
                    ),
                    trends=trends,
                    pending_appraisals=tuple(
                        entry for entry in current.pending_appraisals
                        if self.appraiser is None or entry[0] > before.revision or self._forgets != forgets
                    ),
                    workspace=workspace,
                    last_action_id=current.last_action_id,
                    last_action_result=current.last_action_result,
                    model_confidence=confidence,
                    uncertainty=1.0 - confidence,
                    anticipation_state=anticipation_state,
                    anticipation=anticipation,
                    self_model=replace(
                        current.self_model,
                        available_capabilities=tuple(sorted({tool.capability for tool in self.tools.all()})),
                        confidence=confidence,
                        uncertainty=1.0 - confidence,
                        state_revision=current.revision + 1,
                    ),
                )

                return next_state, cycle, confidence, claimed_predictions

            async with self._lock:
                current = self._state
                available = (current.observations + incoming)[-self._limits[0]:]
                supported = None
                if self.evidence is not None:
                    # Only evidence the runtime holds counts, never the proposal's own claims.
                    for_task = getattr(self.evidence, "for_task", None)
                    check = self.evidence if for_task is None else for_task(active_task or "")
                    supported = check(copy.deepcopy(proposal), copy.deepcopy(available))
                next_state, cycle, _, _ = transition(current)

                selected = self._select_action(proposal.action_candidates)
                sought = sought_needs = None
                if self.seeker is not None and not proposal.action_candidates:
                    recent = tuple(
                        (key, at) for key, at in next_state.sought_needs
                        if cycle - at < self.seeker.retry_after
                    )
                    plan = self.seeker.plan(
                        next_state.information_needs, self.tools.all(), {key for key, _ in recent},
                    )
                    if plan is not None:
                        need, selected = plan
                        sought = need.question
                        recent += ((need_key(sought), cycle),)
                    sought_needs = recent[-self._limits[4]:]
                authorized = False
                executed = False
                action_result = None
                action_error = None
                if selected is not None:
                    tool = self.tools.get(selected.action_id)
                    # If a registry is in use, candidates must match a declared capability.
                    if tool is not None:
                        if tool.capability not in selected.required_capabilities:
                            selected = None
                        else:
                            # Risk, reversibility and required capability come from the
                            # trusted registry, never from model-supplied action metadata.
                            selected = replace(
                                selected,
                                risk=tool.risk,
                                reversible=tool.reversible,
                                required_capabilities=(tool.capability,),
                            )
                    elif self.tools.all():
                        selected = None
                    else:
                        # With no registry nothing vouches for the model's claims, so
                        # the authorizer sees worst-case values and no capabilities.
                        selected = replace(selected, risk=1.0, reversible=False, required_capabilities=())
                    if selected is not None:
                        authorized = bool(self.authorizer.authorize(copy.deepcopy(next_state), copy.deepcopy(selected)))
                        record = {
                            "action_id": selected.action_id,
                            "payload_sha256": hashlib.sha256(repr(selected.payload).encode()).hexdigest(),
                            "risk": selected.risk,
                            "required_capabilities": list(selected.required_capabilities),
                            "authorizer": type(self.authorizer).__name__,
                            "cycle": cycle,
                        }
                        # Recorded before the effect: if this raises, nothing runs.
                        self.audit.append("authorization", {**record, "authorized": authorized})
            if authorized and self.executor is not None:
                # No state lock: evidence keeps arriving while the tool runs.
                try:
                    action_result = await self.executor.execute(selected)
                    executed = True
                except Exception as exc:
                    action_error = f"{type(exc).__name__}: {exc}"
                self.audit.append("execution", {
                    "action_id": selected.action_id, "cycle": cycle, "error": action_error,
                })

            async with self._lock:
                current = self._state
                next_state, cycle, confidence, claimed_predictions = transition(current)
                if sought_needs is not None:
                    next_state = replace(next_state, sought_needs=sought_needs)
                if executed:
                    next_state = replace(
                        next_state,
                        last_action_id=selected.action_id,
                        last_action_result=copy.deepcopy(action_result),
                    )

                evidence_useful = None
                evaluate_evidence = (
                    sought is not None and executed and self.evidence_evaluator is not None
                )
                if sought is not None and executed:
                    # Commit the retrieved observation before scoring it. The evaluator
                    # may call a model or remote service, so it must not hold the state lock.
                    gathered = {
                        "kind": "information",
                        "question": sought,
                        "tool": selected.action_id,
                        "result": copy.deepcopy(action_result),
                        "evidence_useful": None,
                        "evidence_evaluated": self.evidence_evaluator is None,
                        "cycle": cycle,
                    }
                    if isinstance(action_result, str):
                        gathered["text"] = action_result
                    # Without an evaluator, retrieval preserves the legacy resolution
                    # behavior. With one, the need stays open until a positive result.
                    resolved = self.evidence_evaluator is None
                    next_state = replace(
                        next_state,
                        observations=(next_state.observations + (gathered,))[-self._limits[0]:],
                        information_needs=(
                            tuple(need for need in next_state.information_needs
                                  if need_key(need.question) != need_key(sought))
                            if resolved else next_state.information_needs
                        ),
                    )

                record = None
                if depth is not None:
                    record = DecisionRecord(
                        decision_id=f"decision-{next_state.revision}",
                        depth=depth,
                        reason=reason,
                        uncertainty=inputs.uncertainty,
                        need_urgency=inputs.need_urgency,
                        cost_seconds=cost_seconds,
                        proposed_urgency=max((need.urgency for need in proposal.information_needs), default=0.0),
                        prediction_ids=tuple(
                            prediction_id for item in claimed_predictions
                            if (prediction_id := self._prediction_id(item))
                        ),
                        action_executed=executed,
                        action_error=action_error,
                        sought_question=sought,
                        disagreement=disagreement,
                        supported=supported,
                        retrieved_memory_ids=retrieved_ids,
                    )
                    name = f"{depth.value}_performance"
                    next_state = replace(
                        next_state,
                        decisions=(next_state.decisions + (record,))[-self._limits[6]:],
                        decision_count=next_state.decision_count + 1,
                        **{name: getattr(next_state, name).with_decision(
                            cost_seconds,
                            # Runtime-initiated actions say nothing about this depth.
                            executed=executed and sought is None,
                            failed=action_error is not None and sought is None,
                        )},
                    )

                dropped = max(0, len(current.observations) + len(incoming) + int(supported is False)
                              + int(sought is not None and executed) - self._limits[0])
                next_state = replace(next_state, pending_retrieval=tuple(
                    (revision, index - dropped) for revision, index in current.pending_retrieval
                    if revision > before.revision and index >= dropped
                ))
                next_state = replace(
                    next_state, past_events=self._keep(current, (current.observations + incoming)[:dropped]),
                )
                self._state = next_state
                step_result = CognitiveRuntimeStep(
                    revision_before=current.revision,
                    revision_after=next_state.revision,
                    proposal=proposal,
                    selected_action=selected,
                    action_authorized=authorized,
                    action_executed=executed,
                    action_result=copy.deepcopy(action_result),
                    action_error=action_error,
                    decision=record,
                    retrieved_memory_ids=retrieved_ids,
                    sought_question=sought,
                    supported=supported,
                    anticipation=anticipation,
                    evidence_useful=evidence_useful,
                )

            if evaluate_evidence:
                # The tool result is already committed as an untrusted observation.
                # Run potentially slow independent evaluation with no state lock held.
                try:
                    evaluation = await asyncio.to_thread(
                        self.evidence_evaluator, sought, copy.deepcopy(action_result),
                    )
                    if inspect.isawaitable(evaluation):
                        evaluation = await evaluation
                    if evaluation is not None and type(evaluation) is not bool:
                        raise TypeError("evidence_evaluator must return bool or None")
                    evidence_useful = evaluation
                    self.audit.append("information_evidence", {
                        "action_id": selected.action_id,
                        "question_sha256": hashlib.sha256(sought.encode()).hexdigest(),
                        "useful": evidence_useful,
                        "cycle": cycle,
                    })
                except Exception as exc:
                    # Retrieval succeeded; a scoring failure must not discard the
                    # observation or silently call it useful.
                    evidence_useful = None
                    self.audit.append("information_evidence_error", {
                        "action_id": selected.action_id,
                        "cycle": cycle,
                        # Exception messages may echo untrusted tool output; record type only.
                        "error": type(exc).__name__,
                    })

                # Reconcile against the latest state so observations recorded while
                # evaluation was in flight are preserved.
                async with self._lock:
                    current = self._state
                    observations = list(current.observations)
                    for index in range(len(observations) - 1, -1, -1):
                        item = observations[index]
                        if (
                            isinstance(item, Mapping)
                            and item.get("kind") == "information"
                            and item.get("cycle") == cycle
                            and item.get("question") == sought
                            and item.get("tool") == selected.action_id
                        ):
                            updated = dict(item)
                            updated["evidence_useful"] = evidence_useful
                            updated["evidence_evaluated"] = True
                            observations[index] = updated
                            break
                    needs = current.information_needs
                    if evidence_useful is True:
                        needs = tuple(
                            need for need in needs
                            if need_key(need.question) != need_key(sought)
                        )
                    self._state = self._replace(
                        current,
                        observations=tuple(observations),
                        information_needs=needs,
                    )
                    step_result = replace(
                        step_result,
                        revision_after=self._state.revision,
                        evidence_useful=evidence_useful,
                    )

            return step_result

    async def record_prediction_outcome(self, outcome: PredictionOutcome) -> CognitiveRuntimeState:
        """Attach observed evidence to a prior prediction without rewriting it."""
        if not isinstance(outcome, PredictionOutcome):
            raise TypeError("outcome must be PredictionOutcome")
        async with self._lock:
            current = self._state
            matches = [
                item for item in current.predictions
                if self._prediction_id(item) == outcome.prediction_id
            ]
            if not matches:
                raise KeyError(f"unknown prediction_id: {outcome.prediction_id}")
            if len(matches) > 1:
                raise ValueError(f"ambiguous prediction_id: {outcome.prediction_id}")
            prior_outcomes = [
                item for item in current.prediction_outcomes
                if item.prediction_id == outcome.prediction_id
            ]
            if any(item.resolved for item in prior_outcomes):
                raise ValueError(f"prediction already has a resolved outcome: {outcome.prediction_id}")
            if prior_outcomes and not outcome.resolved:
                raise ValueError(f"prediction already has an unresolved outcome: {outcome.prediction_id}")

            calibration = current.prediction_calibration
            agreed = current.agreed_performance
            errors = current.prediction_errors
            self_model = replace(current.self_model, state_revision=current.revision + 1)
            regional_calibrations = dict(current.regional_prediction_calibration)
            decisions = current.decisions
            performance = {
                Depth.FAST: current.fast_performance,
                Depth.DEEP: current.deep_performance,
            }
            if outcome.resolved:
                # Credit the decision that produced the prediction, if retained.
                for index in range(len(decisions) - 1, -1, -1):
                    record = decisions[index]
                    if outcome.prediction_id in record.prediction_ids:
                        updated = replace(record, errors=record.errors + (outcome.error,))
                        decisions = decisions[:index] + (updated,) + decisions[index + 1:]
                        performance[record.depth] = performance[record.depth].with_error(outcome.error)
                        if record.depth is Depth.FAST and record.disagreement == 0.0:
                            agreed = agreed.with_error(outcome.error)
                        break
                prediction = matches[0]
                calibration = calibration.observe(outcome.error, outcome.observed_at)
                errors = (errors + ({
                    "prediction_id": outcome.prediction_id,
                    "expected": copy.deepcopy(prediction.value),
                    "observed": copy.deepcopy(outcome.values),
                    "error": outcome.error,
                    "prediction_confidence": prediction.confidence,
                    "observed_at": outcome.observed_at,
                    "source": "runtime_outcome",
                },))[-self._limits[2]:]
                source = (
                    prediction.metadata.get("source")
                    or prediction.metadata.get("region_id")
                    or prediction.metadata.get("source_id")
                )
                regional = dict(self_model.regional_predictive_reliability)
                if isinstance(source, str) and source:
                    regional_calibration = regional_calibrations.get(source, PredictionCalibration())
                    regional_calibration = regional_calibration.observe(outcome.error, outcome.observed_at)
                    regional_calibrations[source] = regional_calibration
                    regional[source] = 1.0 / (1.0 + regional_calibration.recent_error)
                self_model = replace(
                    self_model,
                    predictive_reliability=calibration.reliability,
                    resolved_prediction_count=calibration.resolved_count,
                    regional_predictive_reliability=tuple(sorted(regional.items())),
                    state_revision=current.revision + 1,
                )

            self._state = self._replace(
                current,
                prediction_outcomes=(current.prediction_outcomes + (outcome,))[-self._limits[2]:],
                prediction_errors=errors,
                prediction_calibration=calibration,
                regional_prediction_calibration=tuple(sorted(regional_calibrations.items())),
                self_model=self_model,
                decisions=decisions,
                fast_performance=performance[Depth.FAST],
                deep_performance=performance[Depth.DEEP],
                agreed_performance=agreed,
            )
            return self.state

    async def resolve_information_need(self, question: str) -> CognitiveRuntimeState:
        """Retire a need once the caller has supplied what it asked for."""
        key = need_key(question)
        async with self._lock:
            current = self._state
            remaining = tuple(
                need for need in current.information_needs if need_key(need.question) != key
            )
            if len(remaining) == len(current.information_needs):
                raise KeyError(f"unknown information need: {question}")
            self._state = self._replace(current, information_needs=remaining)
            return self.state

    async def add_memory(self, record: MemoryRecord) -> CognitiveRuntimeState:
        """Add externally validated evidence; model proposals cannot self-verify memory."""
        await self._append_memory(record)
        return self.state

    async def _append_memory(self, record: MemoryRecord) -> None:
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be MemoryRecord")
        if record.validation is MemoryValidation.VERIFIED and not record.evidence_ids:
            raise ValueError("verified memory requires at least one evidence id")
        async with self._lock:
            current = self._state
            memory = (current.memory + (copy.deepcopy(record),))[-self._limits[3]:]
            self._state = self._replace(current, memory=memory)

    async def forget(
        self,
        *,
        memory_ids: Sequence[str] = (),
        beliefs: Sequence[Mapping[str, Any]] = (),
        predictions: Sequence[Prediction] = (),
        observations: Sequence[Any] = (),
    ) -> CognitiveRuntimeState:
        """Drop content, for example when consent to use it is withdrawn."""
        gone = frozenset(memory_ids)
        async with self._lock:
            current = self._state
            drop_result = current.last_action_result is not None and current.last_action_result in observations
            clear_derived_anticipation = bool(gone or beliefs or predictions or observations)
            self._forgets += clear_derived_anticipation
            retained = {index: item for index, item in enumerate(current.observations) if item not in observations}
            positions = {old: new for new, old in enumerate(retained)}
            texts = {describe(item) for item in observations}
            self._state = self._replace(
                current,
                memory=tuple(r for r in current.memory if r.record_id not in gone),
                beliefs=tuple(b for b in current.beliefs if b not in beliefs),
                predictions=tuple(p for p in current.predictions if p not in predictions),
                observations=tuple(retained.values()),
                past_events=tuple(event for event in current.past_events if event.text not in texts),
                pending_retrieval=tuple(
                    (revision, positions[index]) for revision, index in current.pending_retrieval if index in positions
                ),
                anticipation_state=(
                    AnticipationState() if clear_derived_anticipation else current.anticipation_state
                ),
                anticipation=None if clear_derived_anticipation else current.anticipation,
                last_action_result=None if drop_result else current.last_action_result,
                latent=None if clear_derived_anticipation else current.latent,
                trends=() if clear_derived_anticipation else current.trends,
                pending_appraisals=tuple(
                    entry for entry in current.pending_appraisals if entry[1] not in observations
                ),
            )
            return self.state

    def _keep(self, current: CognitiveRuntimeState, leaving: tuple[Any, ...]) -> tuple[PastEvent, ...]:
        if self._event_search is None:
            return current.past_events
        return remember(current.past_events, leaving, self._max_past_events)

    def _within_budget(self, events: tuple[PastEvent, ...], records: Sequence[MemoryRecord]) -> tuple[PastEvent, ...]:
        """What fits in the retriever's token limit after the memories."""
        limit, count = self.retriever.max_content_tokens, self.retriever.count_tokens
        if limit is None or count is None:
            return events
        limit -= sum(count(record.content) for record in records)
        kept = []
        for event in events:
            if (cost := count(event.text)) <= limit:
                kept.append(event)
                limit -= cost
        return tuple(kept)

    async def _judge(self, observations: tuple[Any, ...]) -> tuple[Mapping[str, float], ...]:
        if self.appraiser is None or not observations:
            return ()
        # May call a local model; keep the event loop free for intake.
        judged = await asyncio.to_thread(self.appraiser, copy.deepcopy(observations))
        if inspect.isawaitable(judged):
            judged = await judged
        judged = tuple(dict(item) for item in judged)
        if len(judged) != len(observations):
            raise ValueError("appraiser must return one mapping for each observation")
        if any({"confidence", "surprise"} & item.keys() for item in judged):
            raise ValueError("confidence and surprise are kept by the runtime")
        return judged

    @staticmethod
    def _describe_trends(state: CognitiveRuntimeState) -> dict[str, dict[str, float]]:
        shown = {
            trend.name: {"overall": trend.overall, "recent": trend.recent, "count": trend.count}
            for trend in state.trends
        }
        errors = state.prediction_calibration
        if errors.resolved_count:
            shown["surprise"] = {
                "overall": errors.mean_error, "recent": errors.recent_error, "count": errors.resolved_count,
            }
        return shown

    @staticmethod
    async def _propose(model: CognitiveModel, context: CognitiveContext) -> CognitiveProposal:
        proposal = model.propose(context)
        if inspect.isawaitable(proposal):
            proposal = await proposal
        if not isinstance(proposal, CognitiveProposal):
            raise TypeError("CognitiveModel.propose must return CognitiveProposal")
        # The model may retain references to its proposal objects. Detach
        # them before the trusted runtime evaluates or commits anything.
        return copy.deepcopy(proposal)

    @staticmethod
    def _prediction_id(prediction: Prediction) -> str:
        return str(prediction.metadata.get("prediction_id") or prediction.metadata.get("id") or "")

    @staticmethod
    def _select_action(candidates: Sequence[ActionCandidate]) -> ActionCandidate | None:
        if not candidates:
            return None
        # Deterministic utility/risk ordering; ties preserve model proposal order.
        return max(enumerate(candidates), key=lambda pair: (
            pair[1].expected_utility - pair[1].risk, -pair[0]
        ))[1]

    def _replace(self, state: CognitiveRuntimeState, **changes: Any) -> CognitiveRuntimeState:
        changes["revision"] = state.revision + 1
        if "self_model" not in changes:
            changes["self_model"] = replace(
                state.self_model, state_revision=state.revision + 1
            )
        return replace(state, **changes)


__all__ = [
    "ActionAuthorizer", "ActionExecutor", "CognitiveRuntimeState",
    "CognitiveRuntimeStep", "DenyActions", "PredictionCalibration", "RuntimeSelfModel", "UnifiedCognitiveRuntime",
]
