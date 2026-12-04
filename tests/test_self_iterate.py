from __future__ import annotations

from pathlib import Path

import pytest

from scripts.self_iterate import (
    IterationConfig,
    build_agent_prompt,
    classify_progress,
    render_command_template,
    score_from_summary,
    summarize_eval_results,
)


def test_summarize_eval_results_tracks_score_and_weaknesses():
    results = [
        {"question_id": "py_001", "category": "python", "score": 0.9, "passed": True},
        {"question_id": "py_002", "category": "python", "score": 0.4, "passed": False},
        {"question_id": "rag_001", "category": "rag", "score": 0.2, "passed": False},
    ]

    summary = summarize_eval_results(results)

    assert summary["total"] == 3
    assert summary["passed"] == 1
    assert summary["avg_score"] == pytest.approx(0.5)
    assert summary["pass_rate"] == pytest.approx(1 / 3, abs=0.001)
    assert summary["worst_5"][0]["id"] == "rag_001"
    assert summary["weakest_categories"][0]["category"] == "rag"


@pytest.mark.parametrize(
    ("score", "best", "expected"),
    [
        (0.5, None, "initial"),
        (0.56, 0.5, "improved"),
        (0.502, 0.5, "stale"),
        (0.48, 0.5, "regressed"),
    ],
)
def test_classify_progress(score, best, expected):
    progress, _delta = classify_progress(
        score,
        best,
        min_delta=0.01,
        regression_tolerance=0.005,
    )
    assert progress == expected


def test_score_from_summary_rejects_unknown_metric():
    with pytest.raises(ValueError):
        score_from_summary({"avg_score": 0.5}, "unknown")


def test_render_command_template_keeps_unknown_placeholders():
    rendered = render_command_template(
        "python train.py --cycle {cycle} --missing {unknown}",
        {"cycle": 3},
    )

    assert "--cycle 3" in rendered
    assert "{unknown}" in rendered


def test_build_agent_prompt_blocks_metric_gaming(tmp_path: Path):
    config = IterationConfig(
        model="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        endpoint="http://localhost:8000/v1",
        test_targets=["tests/test_retrieval_engine.py"],
    )
    summary = {
        "avg_score": 0.42,
        "weakest_categories": [
            {"category": "rag", "avg_score": 0.25, "pass_rate": 0.2},
        ],
        "worst_5": [
            {"id": "rag_001", "category": "rag", "score": 0.1},
        ],
    }

    prompt = build_agent_prompt(summary, config, 2, tmp_path / "eval")

    assert "rag_001" in prompt
    assert "tests/test_retrieval_engine.py" in prompt
    assert "Do not edit eval files" in prompt
