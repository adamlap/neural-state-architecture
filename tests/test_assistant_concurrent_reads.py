"""S-03: reading the assistant while events arrive must not fail."""
from collections import deque

from nsa.server.assistant import SensoryAssistant


class FakeBackend:
    def generate(self, prompt, **kwargs):
        return "ok"


def test_readers_tolerate_events_arriving_while_they_read():
    assistant = SensoryAssistant(FakeBackend(), autonomous=False, clock=lambda: 10.0)
    plain = {"source": "cam", "label": "cat", "detail": "", "line": "cam: cat",
             "start": 9.0, "end": 9.0, "count": 1}

    class ArrivesMidRead(dict):
        """Reading this entry is the moment another thread appends."""

        def __getitem__(self, key):
            if key == "end":
                assistant.episodes.append(dict(plain))
            return super().__getitem__(key)

    for read in (assistant.recent_lines, lambda: assistant.narrative(60.0), lambda: assistant.digest(60.0)):
        assistant.episodes = deque([ArrivesMidRead(plain), dict(plain)], maxlen=100)
        assert read()
