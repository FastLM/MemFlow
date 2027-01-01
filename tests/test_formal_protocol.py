from experiments.formal_protocol import (
    generation_limit,
    infer_ruler_template,
    is_instruct_model,
    normalize_prediction,
    resolve_chat_enabled,
    ruler_generation_limit,
    task_uses_chat,
)


def test_base_qwen_is_not_treated_as_instruct():
    assert not is_instruct_model("models/Qwen2.5-0.5B-ms")
    assert is_instruct_model("models/Qwen2.5-0.5B-Instruct")
    assert is_instruct_model("Meta-Llama-3-8B-Instruct-Q4_K_M.gguf")
    assert resolve_chat_enabled("auto", "models/Qwen2.5-0.5B-ms") is False
    assert resolve_chat_enabled("auto", "models/Qwen2.5-0.5B-Instruct") is True
    assert resolve_chat_enabled("off", "models/Qwen2.5-0.5B-Instruct") is False


def test_chat_template_skips_fewshot_and_code():
    assert task_uses_chat("hotpotqa", True) is True
    assert task_uses_chat("trec", True) is False
    assert task_uses_chat("lcc", True) is False
    assert task_uses_chat("hotpotqa", False) is False


def test_normalize_prediction_extracts_task_answers():
    assert normalize_prediction(
        "passage_count",
        "You are a helpful assistant. The final answer is: 1, 2, 3. After removing duplicates there are 11 unique paragraphs.",
    ) == "11"
    assert normalize_prediction(
        "passage_retrieval_en",
        "The abstract is from Paragraph 8.\nQuestion: extra",
    ) == "Paragraph 8"
    assert normalize_prediction(
        "hotpotqa",
        "Answer: Gates v. Collier\nPassage: leftover",
    ) == "Gates v. Collier"
    assert normalize_prediction(
        "lcc",
        "```\n        return solutions\n```",
    ) == "return solutions"
    summary = normalize_prediction(
        "gov_report",
        "You are a helpful assistant.\nThe report reviews procurement rules.",
    )
    assert "procurement rules" in summary
    assert "helpful assistant" not in summary


def test_official_and_ruler_generation_limits():
    official = {"gov_report": 512, "hotpotqa": 32}
    assert generation_limit("gov_report", official, None, True) == 512
    assert generation_limit("hotpotqa", official, None, True) == 32
    assert generation_limit("gov_report", official, 128, True) == 128
    assert generation_limit("hotpotqa", official, None, False, default=128) == 128
    assert ruler_generation_limit("niah_single_1", None) == 128
    assert ruler_generation_limit("niah_multivalue", None) == 256
    assert infer_ruler_template("models/Qwen2.5-0.5B-Instruct") == "qwen"
    assert infer_ruler_template("Meta-Llama-3-8B-Instruct") == "meta-llama3"
    assert infer_ruler_template("models/Qwen2.5-0.5B-ms") == "base"
