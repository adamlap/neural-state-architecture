"""System 1: a fast, learnable layer between hard-coded reflexes and the language model.

It turns the *shape* of what a sensor just did (waving, heading right, lights changed, ...) into a small feature vector, finds the nearest known situation and, if it
is close enough and clearly ahead of the runner-up, answers immediately with a sentence. Otherwise it abstains and the language model (System 2) is asked.

Known situations start from built-in prototypes with sentence templates, and grow from two sources: the language model's own answers to situations System 1 did not
recognise, and a person teaching it ("this is me making coffee"). It never calls a model itself, so a decision costs microseconds, not seconds.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

FEATURES = ("wave", "updown", "irregular", "right", "left", "up", "down", "dx", "dy", "lights_up", "lights_down", "scene", "local", "appear", "leave", "flicker")
WEIGHTS = {"wave": 2.0, "updown": 2.0, "irregular": 2.0, "right": 1.5, "left": 1.5, "up": 1.2, "down": 1.2, "dx": 1.0, "dy": 1.0, "lights_up": 3.0, "lights_down": 3.0, "scene": 3.0, "local": 0.6, "appear": 3.0, "leave": 3.0, "flicker": 3.0}
ONE_SHOT = {"lights_up", "lights_down", "light_flicker", "scene_change", "appeared", "left"}        # situation names answered at once: they cannot build up over frames


def region_col(name: str) -> int:
    return 0 if name.endswith("left") else 2 if name.endswith("right") else 1


def region_row(name: str) -> int:
    return 0 if name.startswith("upper") else 2 if name.startswith("lower") else 1


def extract(run: Sequence[Mapping[str, Any]], discretes: Sequence[Mapping[str, Any]], now: float, recent: float = 2.4) -> tuple[dict[str, float], dict[str, Any]]:
    """Features of the latest burst of activity: classified on its last ``recent`` seconds, described from the whole run."""
    f = {k: 0.0 for k in FEATURES}
    facts: dict[str, Any] = {"duration": 0.0, "first": None, "last": None, "frames": 0}
    tail = [e for e in run if now - e["end"] <= recent] or [max(run, key=lambda e: e["end"])] if run else []
    frames = sum(e["count"] for e in tail) or 1
    for e in tail:
        lab, w = e["label"], e["count"] / frames
        if lab.startswith("repeated side-to-side"):
            f["wave"] += w
        elif lab.startswith("repeated up-and-down"):
            f["updown"] += w
        elif lab.startswith("repeated irregular"):
            f["irregular"] += w
        else:
            m = re.search(r"moving (left|right|up|down)", e["detail"])
            if m:
                f[m.group(1)] += w
    regions = [m.group(1) for e in run for m in [re.search(r"movement in the ([a-z\-]+)", e["label"])] if m]
    if len(regions) > 1:
        f["dx"] = (region_col(regions[-1]) - region_col(regions[0])) / 2.0
        f["dy"] = (region_row(regions[-1]) - region_row(regions[0])) / 2.0
    if run:
        facts.update(duration=max(max(e["end"] for e in run) - min(e["start"] for e in run), 0.0), frames=sum(e["count"] for e in run), first=regions[0] if regions else None, last=regions[-1] if regions else None)
    for e in discretes:
        lab = e["label"]
        if lab.startswith("lights got brighter"):
            f["lights_up"] = 1.0
        elif lab.startswith("lights got darker"):
            f["lights_down"] = 1.0
        elif lab.startswith("scene changed"):
            f["scene"] = 1.0
        else:
            m = re.fullmatch(r"((?!.*moved)[a-z][a-z ]*?) (appeared|left)", lab)           # object detector: "person appeared", "person left"
            if m:
                f["appear" if m.group(2) == "appeared" else "leave"] = 1.0
                facts["thing"] = m.group(1)
    if f["lights_up"] and f["lights_down"]:                      # brighter and darker within seconds is one thing: the light flickered or was switched back and forth
        f["lights_up"] = f["lights_down"] = f["scene"] = 0.0
        f["flicker"] = 1.0
    if not any(f[k] for k in ("flicker", "wave", "updown", "irregular", "right", "left", "up", "down", "lights_up", "lights_down", "scene", "appear", "leave")) and run:
        f["local"] = 1.0
    return f, facts


@dataclass
class Proto:
    name: str
    center: dict[str, float]
    radius: float
    text: str = ""                    # fixed sentence for learned prototypes; built-ins use ``template``
    template: Optional[str] = None
    source: str = "builtin"
    count: int = 0
    wins: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ThoughtDecision:
    proto: Proto
    confidence: float
    distance: float
    text: str


def _say(template: str, facts: Mapping[str, Any]) -> str:
    first, last = facts.get("first"), facts.get("last")
    path = f", from the {first} to the {last} of the view" if first and last and first != last else " across the view"
    return template.replace("{thing}", str(facts.get("thing") or "something")).replace("{path}", path).replace("{where}", str(last or first or "view"))


BUILTINS = (
    Proto("waving", {"wave": 1.0}, 1.6, template="Something is moving repeatedly from side to side, the way a hand waves."),
    Proto("up_and_down", {"updown": 1.0}, 1.6, template="Something is moving repeatedly up and down."),
    Proto("moving_right", {"right": 1.0, "dx": 0.5}, 1.8, template="Something moved to the right{path}."),
    Proto("moving_left", {"left": 1.0, "dx": -0.5}, 1.8, template="Something moved to the left{path}."),
    Proto("moving_up", {"up": 1.0, "dy": -0.5}, 1.5, template="Something moved upward{path}."),
    Proto("moving_down", {"down": 1.0, "dy": 0.5}, 1.5, template="Something moved downward{path}."),
    Proto("lights_up", {"lights_up": 1.0}, 2.0, template="The lights just got brighter."),
    Proto("lights_down", {"lights_down": 1.0}, 2.0, template="The lights just got darker."),
    Proto("light_flicker", {"flicker": 1.0}, 2.0, template="The light flickered, going brighter and darker within a few seconds."),
    Proto("scene_change", {"scene": 1.0}, 2.0, template="The whole view changed at once, as if the camera was moved or covered."),
    Proto("appeared", {"appear": 1.0}, 2.0, template="A {thing} is in view."),
    Proto("left", {"leave": 1.0}, 2.0, template="The {thing} left."),
    Proto("local_movement", {"local": 1.0}, 1.0, template="There was a little movement in the {where}."),
)


class System1:
    def __init__(self, margin: float = 0.25, max_learned: int = 64) -> None:
        self.protos: list[Proto] = [Proto(p.name, dict(p.center), p.radius, p.text, p.template, p.source) for p in BUILTINS]
        self.margin, self.max_learned = margin, max_learned
        self.decisions = self.abstentions = 0       # abstentions are counted by the caller, once per situation, not per frame

    @staticmethod
    def distance(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        return sum(WEIGHTS[k] * abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in FEATURES)

    def ranked(self, feats: Mapping[str, float]) -> list[tuple[float, Proto]]:
        return sorted(((self.distance(feats, p.center), p) for p in self.protos), key=lambda x: (x[0], x[1].source == "builtin"))

    def match(self, feats: Mapping[str, float]) -> Optional[tuple[float, Proto]]:
        """The nearest known situation if it is inside its radius and clearly ahead of any other (a person's own teaching is never second-guessed); otherwise ``None``."""
        if not any(feats.values()):
            return None
        ranked = self.ranked(feats)
        d0, best = ranked[0]
        if d0 > best.radius or (best.source != "user" and len(ranked) > 1 and ranked[1][0] - d0 < self.margin):
            return None
        return d0, best

    def decide(self, feats: Mapping[str, float], facts: Mapping[str, Any]) -> Optional[ThoughtDecision]:
        """A decision, or ``None`` to ask System 2 (the language model)."""
        m = self.match(feats)
        if m is None:
            return None
        d0, best = m
        best.count += 1
        text = _say(best.template, facts) if best.template else best.text
        return ThoughtDecision(best, round(max(0.0, 1.0 - d0 / best.radius), 3), round(d0, 3), text)

    def learn(self, feats: Mapping[str, float], text: str, source: str, name: str = "") -> Proto:
        """Remember a situation System 1 did not recognise, with the sentence someone (the language model, or a person) said about it."""
        if not any(feats.values()):
            raise ValueError("nothing to learn from an empty situation")
        near = [p for p in self.protos if p.source != "builtin" and self.distance(feats, p.center) <= 0.4]
        if near:                                                          # same situation again: update it instead of adding a duplicate
            p = near[0]
            p.center = {k: 0.8 * p.center.get(k, 0.0) + 0.2 * feats.get(k, 0.0) for k in FEATURES}
            p.text, p.source = text, source
            return p
        learned = [p for p in self.protos if p.source != "builtin"]
        if len(learned) >= self.max_learned:
            self.protos.remove(min(learned, key=lambda p: p.count))
        p = Proto(name or f"learned-{len(learned) + 1}", {k: v for k, v in feats.items() if v}, 0.7, text=text, source=source)
        self.protos.append(p)
        return p

    def snapshot(self) -> dict:
        """Return all learned and built-in prototypes in a versioned format."""
        import json

        records = []
        for proto in self.protos:
            record = {
                "name": proto.name, "center": dict(proto.center), "radius": proto.radius,
                "text": proto.text, "template": proto.template, "source": proto.source,
                "count": proto.count, "wins": proto.wins, "meta": dict(proto.meta),
            }
            try:
                json.dumps(record, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("System 1 snapshot contains non-JSON data") from exc
            records.append(record)
        return {
            "schema": "nsa.system1.v1", "margin": self.margin,
            "max_learned": self.max_learned, "decisions": self.decisions,
            "abstentions": self.abstentions, "protos": records,
        }

    def restore(self, snapshot: dict) -> None:
        """Validate the complete prototype set before replacing live System 1 state."""
        import math

        expected = {"schema", "margin", "max_learned", "decisions", "abstentions", "protos"}
        if type(snapshot) is not dict or set(snapshot) != expected or snapshot.get("schema") != "nsa.system1.v1":
            raise ValueError("invalid System 1 snapshot schema")
        margin, maximum = snapshot["margin"], snapshot["max_learned"]
        decisions, abstentions, records = snapshot["decisions"], snapshot["abstentions"], snapshot["protos"]
        if type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0:
            raise ValueError("invalid System 1 margin")
        if type(maximum) is not int or maximum < 0 or type(decisions) is not int or decisions < 0 or type(abstentions) is not int or abstentions < 0:
            raise ValueError("invalid System 1 counters")
        if type(records) is not list:
            raise ValueError("invalid System 1 prototype list")
        fields = {"name", "center", "radius", "text", "template", "source", "count", "wins", "meta"}
        restored = []
        names = set()
        for record in records:
            if type(record) is not dict or set(record) != fields:
                raise ValueError("invalid System 1 prototype fields")
            if type(record["name"]) is not str or not record["name"] or record["name"] in names:
                raise ValueError("invalid or duplicate System 1 prototype name")
            names.add(record["name"])
            center = record["center"]
            if type(center) is not dict or any(key not in FEATURES or type(value) not in (int, float) or not math.isfinite(value) for key, value in center.items()):
                raise ValueError("invalid System 1 prototype center")
            if type(record["radius"]) not in (int, float) or not math.isfinite(record["radius"]) or record["radius"] <= 0:
                raise ValueError("invalid System 1 prototype radius")
            if type(record["text"]) is not str or (record["template"] is not None and type(record["template"]) is not str) or type(record["source"]) is not str:
                raise ValueError("invalid System 1 prototype text")
            if type(record["count"]) is not int or record["count"] < 0 or type(record["wins"]) is not int or record["wins"] < 0 or type(record["meta"]) is not dict:
                raise ValueError("invalid System 1 prototype metadata")
            restored.append(Proto(
                record["name"], {key: float(value) for key, value in center.items()},
                float(record["radius"]), record["text"], record["template"],
                record["source"], record["count"], record["wins"], dict(record["meta"]),
            ))
        builtin_names = {proto.name for proto in BUILTINS}
        if not builtin_names.issubset(names) or sum(proto.source != "builtin" for proto in restored) > maximum:
            raise ValueError("System 1 snapshot omits built-ins or exceeds learned prototype capacity")
        self.margin, self.max_learned = float(margin), maximum
        self.decisions, self.abstentions, self.protos = decisions, abstentions, restored

    def stats(self) -> dict[str, Any]:
        return {"decisions": self.decisions, "abstentions": self.abstentions, "learned": [{"name": p.name, "text": p.text[:80], "source": p.source, "used": p.count} for p in self.protos if p.source != "builtin"]}


class EmbeddingIndex:
    """Nearest-neighbour recognition on learned embeddings (an image or audio embedding, any fixed-length vector), the same abstain-or-answer rule as ``System1``.

    A person or the language model names a vector once; later vectors close enough in cosine similarity, and clearly closer than the runner-up of a different name,
    get that name back for free. Nothing here produces embeddings: a browser or server model has to (not wired up yet)."""

    def __init__(self, threshold: float = 0.9, margin: float = 0.03, max_items: int = 256) -> None:
        self.threshold, self.margin, self.max_items = threshold, margin, max_items
        self.items: list[tuple[list[float], str, str]] = []

    @staticmethod
    def _unit(v: Sequence[float]) -> list[float]:
        n = sum(x * x for x in v) ** 0.5
        return [x / n for x in v] if n else list(v)

    def add(self, vec: Sequence[float], name: str, source: str = "user") -> None:
        if not any(vec):
            raise ValueError("empty embedding")
        if len(self.items) >= self.max_items:
            self.items.pop(0)
        self.items.append((self._unit(vec), name, source))

    def recognise(self, vec: Sequence[float]) -> Optional[tuple[str, float]]:
        if not self.items or not any(vec):
            return None
        u = self._unit(vec)
        best: dict[str, float] = {}
        for w, name, _ in self.items:
            if len(w) == len(u):
                best[name] = max(best.get(name, -1.0), sum(a * b for a, b in zip(u, w)))
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        if not ranked or ranked[0][1] < self.threshold or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < self.margin):
            return None
        return ranked[0][0], round(ranked[0][1], 3)
