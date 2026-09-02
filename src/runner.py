"""
ExperimentRunner

Writes the generated training code and config to disk,
executes the training script in a subprocess, and parses
the output metric.
"""

import subprocess
import sys
import re
import math
from pathlib import Path

from src.schemas import ExperimentConfig, ReproductionResult


def run_experiment(
    training_code: str,
    config_yaml: str,
    config: ExperimentConfig,
    output_dir: str,
) -> ReproductionResult:
    """
    Execute the generated training script safely in a subprocess.

    1. Writes train.py and config.yaml to output_dir.
    2. Runs train.py with the current Python interpreter.
    3. Parses stdout for the RESULT line.
    4. Returns a ReproductionResult.
    """
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    # Write generated files
    train_file = output_path / "train.py"
    config_file = output_path / "config.yaml"
    train_file.write_text(training_code, encoding="utf-8")
    config_file.write_text(config_yaml, encoding="utf-8")
    print(f"  Saved train.py ({len(training_code):,} chars)")
    print(f"  Saved config.yaml")

    # Execute training
    print(f"  Running training with: {sys.executable}")
    try:
        result = subprocess.run(
            [sys.executable, str(train_file)],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(output_path),
        )

        stdout = result.stdout or ""
        stderr = result.stderr or ""

        # Show training output
        if stdout.strip():
            lines = stdout.strip().split("\n")
            for line in lines[-10:]:
                print(f"    {line}")

        if result.returncode != 0:
            error_msg = stderr[:500] if stderr else "Unknown error"
            print(f"  Training FAILED (exit code {result.returncode})")
            if stderr:
                # Show first few lines of error
                for line in stderr.strip().split("\n")[:5]:
                    print(f"    ERR: {line}")
            return ReproductionResult(
                reproduced_score=0.0,
                metric_name=config.metric_name,
                training_loss=float("inf"),
                success=False,
                error_message=f"Exit code {result.returncode}: {error_msg}",
            )

        # Parse output
        score, loss = _parse_training_output(stdout, config.metric_name)
        print(f"  Parsed metric: {config.metric_name}={score:.4f}")

        return ReproductionResult(
            reproduced_score=score,
            metric_name=config.metric_name,
            training_loss=loss,
            success=True,
        )

    except subprocess.TimeoutExpired:
        print("  Training TIMED OUT (300s limit)")
        return ReproductionResult(
            reproduced_score=0.0,
            metric_name=config.metric_name,
            training_loss=float("inf"),
            success=False,
            error_message="Training timed out after 300 seconds",
        )
    except Exception as e:
        print(f"  Training FAILED: {e}")
        return ReproductionResult(
            reproduced_score=0.0,
            metric_name=config.metric_name,
            training_loss=float("inf"),
            success=False,
            error_message=str(e),
        )


def _parse_training_output(
    stdout: str, metric_name: str
) -> tuple[float, float]:
    """
    Parse training script stdout to extract the final metric and loss.

    Looks for lines matching:
        RESULT:<metric_name>=<value>
        Loss: <value>  (or loss=<value>, loss: <value>)
    """
    score = 0.0
    loss = float("inf")
    found_result = False

    for line in stdout.strip().split("\n"):
        # Match RESULT:<anything>=<number>
        result_match = re.search(
            r"RESULT:\s*(\S+)\s*=\s*(-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)",
            line,
            re.IGNORECASE,
        )
        if result_match:
            reported_metric = result_match.group(1)
            if reported_metric.lower() != metric_name.lower():
                continue
            score = float(result_match.group(2))
            found_result = True

        # Match loss values (take the last one found)
        loss_match = re.search(
            r"[Ll]oss[:\s=]+(-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)",
            line,
            re.IGNORECASE,
        )
        if loss_match:
            loss = float(loss_match.group(1))

    if not found_result:
        raise ValueError(
            f"Training output did not contain RESULT:{metric_name}=<value>."
        )
    if not math.isfinite(score):
        raise ValueError("Training metric must be a finite number.")
    if not math.isfinite(loss) and loss != float("inf"):
        raise ValueError("Training loss must be a finite number.")

    return score, loss
