from rag.generation.grading import grade_batch, parse_grades
from rag.generation.llm import LLMClient, UsageMeter


def test_parse_grades_json():
    raw = 'Here you go: ["relevant", "Irrelevant", "ambiguous"]'
    assert parse_grades(raw, 3) == ["relevant", "irrelevant", "ambiguous"]


def test_parse_grades_prose_fallback():
    raw = "1. relevant\n2. irrelevant\n3. relevant"
    assert parse_grades(raw, 3) == ["relevant", "irrelevant", "relevant"]


def test_parse_grades_wrong_count_is_rejected():
    assert parse_grades('["relevant", "relevant"]', 3) is None
    assert parse_grades("no labels here", 2) is None


def test_grade_batch_falls_back_to_single_calls(fake_chat_factory):
    chat = fake_chat_factory(["garbage", "relevant", "irrelevant"])
    meter = UsageMeter()
    assert grade_batch(LLMClient(chat, "m"), "q", ["a", "b"], meter) == ["relevant", "irrelevant"]
    assert len(chat.calls) == 3
    assert meter.calls == 3 and meter.input_tokens == 30 and meter.output_tokens == 15


def test_grade_batch_empty_makes_no_call(fake_chat_factory):
    chat = fake_chat_factory([])
    assert grade_batch(LLMClient(chat, "m"), "q", []) == []
    assert chat.calls == []
