import pytest

from src.code_generator import generate_training_code
from src.evaluator import compute_reproducibility_score
from src.runner import _parse_training_output
from src.schemas import ExperimentConfig, ReproductionResult


def make_config(**overrides):
    values = {
        "dataset": "MNIST",
        "model_architecture": "MLP",
        "reported_score": 0.9,
    }
    values.update(overrides)
    return ExperimentConfig(**values)


def test_parse_training_output_requires_matching_metric():
    assert _parse_training_output(
        "Batch 1/1 - Loss: 0.25\nRESULT:accuracy=0.8750", "accuracy"
    ) == (0.875, 0.25)

    with pytest.raises(ValueError, match="did not contain RESULT"):
        _parse_training_output("RESULT:loss=0.25", "accuracy")


def test_reproducibility_score_handles_success_and_failure():
    config = make_config()
    success = ReproductionResult(
        reproduced_score=0.81,
        metric_name="accuracy",
        training_loss=0.2,
    )
    failed = success.model_copy(update={"success": False})

    assert compute_reproducibility_score(config, success) == 90.0
    assert compute_reproducibility_score(config, failed) == 0.0


def test_code_generator_removes_markdown_fence():
    class FakeResponse:
        content = "```python\nprint('ok')\n```"

    class FakeLLM:
        def invoke(self, prompt):
            return FakeResponse()

    assert generate_training_code(make_config(), FakeLLM()) == "print('ok')"
