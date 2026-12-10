"""Unit tests for dual-mode ablation proposers (including Mode B OpenAI-compatible LLM backend)."""
from __future__ import annotations

import numpy as np

from experiments.coord_puct.proposers import (
    EvolutionaryProposer,
    OpenAICompatibleLLMProposer,
    VERIFIERS,
    build_official_prompt,
    extract_last_python_codeblock,
    make_initial_states,
)


def test_official_verifiers_and_initial_states() -> None:
    """Official verifiers load without Tinker and validate initial states across all 3 tasks."""
    for task in ("circle_packing", "erdos_min_overlap", "ac1"):
        states = make_initial_states(task=task, batch_size=2, seed=0)
        assert len(states) == 2
        for s in states:
            assert s.value is not None and np.isfinite(s.value)
            if task == "ac1":
                assert 1000 <= len(s.construction) <= 100000
                assert VERIFIERS["verify_ac1_solution"](s.construction)
            elif task == "erdos_min_overlap":
                assert len(s.construction) <= 1000
                h = np.asarray(s.construction, dtype=np.float64)
                assert VERIFIERS["verify_erdos_solution"]((h, -s.value, h.size))
            else:
                arr = np.asarray(s.construction, dtype=np.float64)
                assert arr.shape == (26, 3)
                assert VERIFIERS["check_packing_correctness"](arr[:, :2], arr[:, 2], 26)


def test_evolutionary_proposer_valid_outputs() -> None:
    """Mode A evolutionary proposer produces verified child states across all 3 tasks."""
    for task in ("circle_packing", "erdos_min_overlap", "ac1"):
        parent = make_initial_states(task=task, batch_size=1, seed=1)[0]
        proposer = EvolutionaryProposer(task=task, seed=1)
        children = proposer.propose(parent, num_rollouts=4, step=1)
        assert len(children) >= 1
        for child in children:
            assert child.value is not None and np.isfinite(child.value)
            if task == "ac1":
                assert 1000 <= len(child.construction) <= 100000


def test_llm_proposer_mode_b_end_to_end_mocked() -> None:
    """Mode B OpenAI-compatible LLM proposer formats requests, extracts code without regex, and verifies output."""
    parent = make_initial_states(task="erdos_min_overlap", batch_size=1, seed=0)[0]
    prompt = build_official_prompt("erdos_min_overlap", parent)
    assert "initial_h_values" in prompt
    assert "verify_c5_solution" in prompt

    captured: dict = {}

    def _mock_post(url: str, payload: dict, headers: dict) -> dict:
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        reply = (
            "Here is an improved step function construction:\n"
            "```python\n"
            "def run(seed=42, budget_s=30, **kwargs):\n"
            "    h = np.array(initial_h_values, dtype=np.float64)\n"
            "    n = h.size\n"
            "    h = np.clip(0.5 * h + 0.25, 0.0, 1.0)\n"
            "    h = h * ((n / 2.0) / np.sum(h))\n"
            "    c5 = float(np.max(np.correlate(h, 1.0 - h, mode='full') * (2.0 / n)))\n"
            "    return h, c5, n\n"
            "```\n"
        )
        return {"choices": [{"message": {"content": reply}}]}

    proposer = OpenAICompatibleLLMProposer(
        task="erdos_min_overlap",
        base_url="http://localhost:8000/v1",
        api_key="test-key",
        model_name="mock-model",
        request_fn=_mock_post,
    )
    children = proposer.propose(parent, num_rollouts=1, step=1)
    assert captured["url"] == "http://localhost:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["payload"]["model"] == "mock-model"
    assert len(children) == 1
    assert children[0].value is not None and children[0].value < 0.0
    assert "def run(" in children[0].code

    # Verify non-regex codeblock extraction handles multiple blocks.
    extracted = extract_last_python_codeblock("```python\nx = 1\n```\ntext\n```python\ny = 2\n```")
    assert extracted == "y = 2"
