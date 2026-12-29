"""Deterministic cognitive substrate for the public NSA/CCE runtime."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from math import log2
from typing import Any


def _clip(value:float)->float:return max(0.,min(1.,float(value)))
def _entropy(values:Sequence[float])->float:
    total=sum(max(0.,x) for x in values)
    if total<=0 or len(values)<=1:return 0.
    return sum(-(x/total)*log2(x/total) for x in values if x>0)/log2(len(values))
@dataclass(frozen=True)
class CognitiveSwitches:
    workspace:bool=True; recurrence:bool=True; predictive_processing:bool=True; self_model:bool=True; integration:bool=True
@dataclass(frozen=True)
class WorkspaceCandidate:
    key:str; content:Any; salience:float; confidence:float; novelty:float=0.; source:str="unknown"
    @property
    def competition_score(self)->float:return _clip(.45*self.salience+.30*self.confidence+.25*self.novelty)
@dataclass(frozen=True)
class WorkspaceState:
    capacity:int=4; active:tuple[str,...]=(); ignition_count:int=0; broadcast_count:int=0; broadcast_history:tuple[str,...]=(); last_ignition:tuple[str,...]=()
@dataclass(frozen=True)
class Prediction:
    key:str; value:float; precision:float=1.; age:int=0
@dataclass(frozen=True)
class PredictionState:
    predictions:tuple[Prediction,...]=(); total_error:float=0.; mean_error:float=0.; uncertainty:float=0.; update_count:int=0
@dataclass(frozen=True)
class IntegrationGraph:
    nodes:tuple[str,...]=(); edges:tuple[tuple[str,str,float],...]=(); integration:float=0.; causal_influence:tuple[tuple[str,str,float],...]=()
@dataclass(frozen=True)
class SelfModelState:
    internal_state:Mapping[str,float]=field(default_factory=dict); predicted_self:Mapping[str,float]=field(default_factory=dict); prediction_error:float=0.; confidence:float=0.; metacognitive_signal:float=0.; update_count:int=0
@dataclass(frozen=True)
class CognitiveMetrics:
    workspace_ignitions:int=0; broadcast_coverage:float=0.; prediction_error:float=0.; integration:float=0.; recurrence:float=0.; self_model_accuracy:float=0.; cognitive_continuity:float=0.; information_gain:float=0.
@dataclass(frozen=True)
class CognitiveState:
    cycle:int=0; workspace:WorkspaceState=field(default_factory=WorkspaceState); prediction:PredictionState=field(default_factory=PredictionState); integration:IntegrationGraph=field(default_factory=IntegrationGraph); self_model:SelfModelState=field(default_factory=SelfModelState); metrics:CognitiveMetrics=field(default_factory=CognitiveMetrics); last_observation:Any=None; last_action:Any=None; recurrence_trace:tuple[str,...]=(); switches:CognitiveSwitches=field(default_factory=CognitiveSwitches)
    def to_dict(self)->dict[str,Any]:return asdict(self)
class CognitiveSubstrate:
    def __init__(self,*,switches:CognitiveSwitches|None=None,workspace_capacity:int=4)->None:
        if workspace_capacity<1:raise ValueError("workspace_capacity must be >= 1")
        self.switches=switches or CognitiveSwitches(); self.workspace_capacity=workspace_capacity
    @staticmethod
    def information_gain(prior_uncertainty:float,observation_confidence:float)->float:return _clip(_clip(prior_uncertainty)*_clip(observation_confidence))
    def _candidates(self, observation: Any, confidence: float, prediction: PredictionState) -> list[WorkspaceCandidate]:
        text=str(observation); words=[w for w in text.split() if w]; novelty=1. if not words else min(1.,len(set(words))/max(1,len(words)))
        candidates = [WorkspaceCandidate("observation", observation, _clip(confidence), _clip(confidence), novelty, "perception")]
        if self.switches.predictive_processing:
            error = self._prediction_error(prediction, observation)
            candidates.append(WorkspaceCandidate("prediction_error", error, error, .8, novelty, "prediction"))
        return candidates
    @staticmethod
    def _prediction_error(prediction:PredictionState,observation:Any)->float:
        if not prediction.predictions:return 1.
        try:observed=float(observation)
        except (TypeError,ValueError):return prediction.mean_error
        return min(1.,min(abs(observed-p.value)*max(0.,p.precision) for p in prediction.predictions))
    def _select_workspace(self,candidates:Sequence[WorkspaceCandidate],previous:WorkspaceState)->WorkspaceState:
        if not self.switches.workspace:return replace(previous,capacity=self.workspace_capacity,active=(),last_ignition=())
        selected=sorted(candidates,key=lambda c:(-c.competition_score,c.key))[:self.workspace_capacity]; keys=tuple(c.key for c in selected); ignited=keys!=previous.active; history=(previous.broadcast_history+keys)[-64:]
        return replace(previous,capacity=self.workspace_capacity,active=keys,ignition_count=previous.ignition_count+int(ignited),broadcast_count=previous.broadcast_count+int(bool(keys)),broadcast_history=history,last_ignition=keys if ignited else ())
    def _update_prediction(self,previous:PredictionState,observation:Any)->PredictionState:
        if not self.switches.predictive_processing:return previous
        try:observed=float(observation)
        except (TypeError,ValueError):value=None; error=previous.mean_error
        else:value=observed; error=1. if not previous.predictions else min(1.,min(abs(observed-p.value) for p in previous.predictions))
        if value is None:updated=[replace(p,age=p.age+1) for p in previous.predictions]
        elif previous.predictions:updated=[replace(p,value=p.value+.25*(value-p.value),age=0) for p in previous.predictions]
        else:updated=[Prediction("observation",value,1.)]
        mean=_clip(.75*previous.mean_error+.25*error); return replace(previous,predictions=tuple(updated),total_error=previous.total_error+error,mean_error=mean,uncertainty=mean,update_count=previous.update_count+1)
    def _integrate(self,previous:IntegrationGraph,workspace:WorkspaceState,prediction:PredictionState,self_model:SelfModelState)->IntegrationGraph:
        if not self.switches.integration:return previous
        nodes=("perception","prediction","attention","workspace","self"); edges=tuple((a,b,1.) for a,b in (("perception","prediction"),("prediction","attention"),("attention","workspace"),("workspace","self"),("self","prediction"))); active_factor=len(workspace.active)/max(1,workspace.capacity); integration=_clip(.30*active_factor+.30*(1.-prediction.mean_error)+.40*self_model.confidence); return replace(previous,nodes=nodes,edges=edges,integration=integration,causal_influence=edges)
    def _update_self_model(self,previous:SelfModelState,state:CognitiveState,observation:Any)->SelfModelState:
        if not self.switches.self_model:return previous
        internal = {
            "prediction_error": state.prediction.mean_error,
            "workspace_load": len(state.workspace.active) / max(1, state.workspace.capacity),
            "integration": state.integration.integration,
        }
        predicted = dict(previous.internal_state)
        error = sum(abs(value - predicted.get(key, 0.0)) for key, value in internal.items()) / len(internal)
        accuracy = _clip(1.0 - error) if predicted else 0.0
        return SelfModelState(internal, predicted, error, accuracy, _clip(error), previous.update_count + 1)

    def transition(self,state:CognitiveState,observation:Any,*,confidence:float=1.,action:Any=None)->CognitiveState:
        candidates = self._candidates(observation, confidence, state.prediction)
        workspace = self._select_workspace(candidates, state.workspace)
        prediction = self._update_prediction(state.prediction, observation)
        recurrence = 0.0
        if (self.switches.recurrence and self.switches.predictive_processing and self.switches.workspace
                and "prediction_error" in state.workspace.active and state.prediction.predictions):
            feedback = _clip(state.prediction.uncertainty * confidence)
            forecasts = tuple(
                replace(new, value=new.value + feedback * (new.value - old.value))
                for old, new in zip(state.prediction.predictions, prediction.predictions)
            )
            recurrence = _clip(max(abs(new.value - base.value)
                                   for new, base in zip(forecasts, prediction.predictions)))
            prediction = replace(prediction, predictions=forecasts)

        def downstream(signal: WorkspaceState) -> tuple[SelfModelState, IntegrationGraph]:
            provisional = replace(state, prediction=prediction, workspace=signal,
                                  last_observation=observation, last_action=action)
            estimate = self._update_self_model(state.self_model, provisional, observation)
            graph = self._integrate(state.integration, signal, prediction, estimate)
            return estimate, graph

        self_model, integration = downstream(workspace)
        coverage = 0.0
        if workspace.active:
            silent_self, silent_graph = downstream(replace(workspace, active=()))
            coverage = (int(self_model != silent_self) + int(integration != silent_graph)) / 2
        metrics = CognitiveMetrics(
            workspace.ignition_count, coverage, prediction.mean_error, integration.integration,
            recurrence, self_model.confidence, _clip(1.0 - prediction.mean_error),
            self.information_gain(prediction.uncertainty, confidence),
        )
        trace = (state.recurrence_trace + (("feedback",) if recurrence else ())) [-64:]
        return CognitiveState(state.cycle + 1, workspace, prediction, integration, self_model,
                              metrics, observation, action, trace, self.switches)
__all__=["CognitiveMetrics","CognitiveState","CognitiveSubstrate","CognitiveSwitches","IntegrationGraph","Prediction","PredictionState","SelfModelState","WorkspaceCandidate","WorkspaceState"]
