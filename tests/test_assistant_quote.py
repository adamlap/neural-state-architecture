"""The assistant copies the log lines it answers from, and NSA checks the copy."""
import pytest

from nsa.server.assistant import QUOTE_FIRST, SensoryAssistant, real_lines, split_quote

LOG = ["[14:41:11] webcam: lamp switched off", "[14:41:20] webcam: cat at the window", "[14:41:44] microphone: doorbell"]


class Backend:
    model = "fake"

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, **_):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def ask(*replies, quote_first=True):
    backend = Backend(*replies)
    assistant = SensoryAssistant(backend, clock=lambda: 110.0, autonomous=False, quote_first=quote_first)
    for t, label in ((100, "lamp switched off"), (105, "cat at the window")):
        assistant.record({"t": t, "source": "webcam", "label": label, "detail": "", "selected": True,
                          "prediction_error": 0.1, "amount": 0.0, "discrete": True})
    try:
        return assistant.ask("When did the lamp go off?"), backend.prompts, assistant.log()
    finally:
        assistant.close()


def test_a_reply_is_split_and_other_replies_are_kept_whole():
    assert split_quote("LINES: a\nb\nANSWER: c") == ("a\nb", "c")
    assert split_quote("It was the lamp.") == ("", "It was the lamp.")
    assert split_quote("LINES: a\nANSWER:") == ("", "LINES: a\nANSWER:")


def test_a_copy_with_the_wrong_time_stands_for_the_real_line():
    assert real_lines(LOG[0], LOG) == ([LOG[0]], True)
    assert real_lines("[14:41:20] webcam: lamp switched off", LOG) == ([LOG[0]], False)
    assert real_lines("microphone: doorbell x1", LOG) == ([LOG[2]], False)
    assert real_lines("none", LOG) == ([], False)
    assert real_lines("anything", []) == ([], False)


def test_an_exact_copy_needs_one_call_and_the_answer_is_shown_without_it():
    _, _, log = ask("x", quote_first=False)
    out, prompts, _ = ask(f"LINES: {log[0]}\nANSWER: At that time.")
    assert out["answer"] == "At that time." and out["quote"] == log[0]
    assert len(prompts) == 1 and prompts[0].endswith(QUOTE_FIRST)


def test_an_invented_line_is_replaced_and_the_question_asked_again():
    out, prompts, log = ask("LINES: [09:09:09] webcam: lamp switched off\nANSWER: At 09:09:09.", "The real time.")
    assert out["answer"] == "The real time." and out["quote"] == log[0]
    assert log[0] in prompts[1] and log[1] not in prompts[1] and "09:09:09" not in prompts[1]


def test_a_list_is_answered_from_the_whole_log():
    _, plain, log = ask("x", quote_first=False)
    out, prompts, _ = ask(f"LINES: {log[0]}\n{log[1]}\nANSWER: Two things.", "All of them.")
    assert out["answer"] == "All of them." and out["quote"] == "" and prompts[1] == plain[0]


@pytest.mark.parametrize("reply", ["LINES: none\nANSWER: I did not observe it.", "I did not observe it."])
def test_saying_it_was_not_seen_stands(reply):
    out, prompts, _ = ask(reply)
    assert out["answer"] == "I did not observe it." and out["quote"] == "" and len(prompts) == 1


@pytest.mark.parametrize("reply", ["LINES: unrelated archive entry\nANSWER: At 09:09:09.",
                                   "LINES: none\nANSWER: At 09:09:09.", "At 09:09:09."])
def test_missing_source_suppresses_specific_answer(reply):
    out, prompts, _ = ask(reply)
    assert out["blocked"] and not out["answer"] and len(prompts) == 1
    assert out["evidence_status"] == "unsupported"


def test_a_real_quote_does_not_validate_a_different_timestamp():
    _, _, log = ask("x", quote_first=False)
    out, _, _ = ask(f"LINES: {log[0]}\nANSWER: At 09:09:09.")
    assert out["blocked"] and not out["answer"]
    out, _, _ = ask(f"LINES: {log[0]}\nANSWER: {log[0]}")
    assert out["evidence_status"] == "supported"


def test_abstention_and_unverified_are_distinct():
    out, _, _ = ask("LINES: none\nANSWER: I did not observe it.")
    assert not out["blocked"] and out["evidence_status"] == "abstained"
    out, _, _ = ask("plain", quote_first=False)
    assert out["evidence_status"] == "unverified"


@pytest.mark.parametrize("answer", ["None of the log lines mention applause.", "none", "I didn\u2019t see a van.",
                                    "No, nothing in the log says so.", "I do not have that information."])
def test_a_denial_in_the_models_own_words_is_kept(answer):
    out, _, _ = ask(f"LINES: none\nANSWER: {answer}")
    assert out["answer"] == answer and not out["blocked"] and out["evidence_status"] == "abstained"


@pytest.mark.parametrize("answer", ["None before 09:09:09.", "Nobody but Omar came."])
def test_a_claim_worded_like_a_denial_still_needs_a_line(answer):
    out, _, _ = ask(f"LINES: none\nANSWER: {answer}")
    assert out["blocked"] and not out["answer"]


def test_it_can_be_turned_off():
    out, prompts, _ = ask("LINES: x\nANSWER: y", quote_first=False)
    assert out["answer"] == "LINES: x\nANSWER: y" and QUOTE_FIRST not in prompts[0]


@pytest.mark.parametrize("name, expected", [("qwen2.5:3b", True), ("llama3.1:8b", True), ("qwen2.5:1.5b", False),
                                            ("mystery", False)])
def test_only_models_large_enough_are_asked_for_the_lines(name, expected):
    backend = Backend()
    backend.model = name
    assistant = SensoryAssistant(backend, autonomous=False)
    assert assistant.quote_first is expected
    assistant.close()
