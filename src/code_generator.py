"""
CodeGenerationAgent

Uses an LLM to generate a complete PyTorch training script and a YAML
configuration file based on the extracted experiment configuration.
"""

import yaml
import re
from langchain_openai import ChatOpenAI
from src.schemas import ExperimentConfig


CODE_GEN_PROMPT = """You are an expert PyTorch engineer. Generate a COMPLETE, SELF-CONTAINED, RUNNABLE Python training script.

EXPERIMENT CONFIGURATION:
- Dataset: {dataset}
- Model Architecture: {model_architecture}
- Optimizer: {optimizer}
- Learning Rate: {learning_rate}
- Epochs: 1 (mock run — only 1 epoch regardless of paper)
- Batch Size: {batch_size}
- Evaluation Metric: {metric_name}
- Task Type: {task_type}
- Number of Classes: {num_classes}
- Input Dimension: {input_dim}

STRICT REQUIREMENTS — follow these EXACTLY:

1. SYNTHETIC DATA: Generate random tensors as training/test data.
   - For classification: random float inputs, random integer labels in [0, num_classes).
   - For regression: random float inputs, random float targets.
   - Use 1000 training samples and 200 test samples.

2. MODEL: Build a simplified PyTorch nn.Module inspired by the described architecture.
   - Use nn.Linear, nn.Conv2d, nn.ReLU, nn.BatchNorm1d/2d as appropriate.
   - Keep it simple — a 2-4 layer network is fine.

3. TRAINING LOOP:
   - Read hyperparameters from a "config.yaml" file in the same directory.
   - Use the specified optimizer and learning rate.
   - Train for exactly 1 epoch.
   - Print loss every 5 batches: "Batch X/Y — Loss: Z.ZZZZ"

4. EVALUATION:
   - After training, evaluate on the test set.
   - For classification accuracy: (correct / total).
   - For other metrics: compute appropriately.

5. OUTPUT FORMAT — the VERY LAST line of stdout MUST be:
   RESULT:{metric_name}={{value:.4f}}
   Example: RESULT:accuracy=0.4523

6. IMPORTS: Only use torch, yaml, os, sys, numpy (standard + torch).

7. Set torch.manual_seed(42) and numpy.random.seed(42) at the start.

8. Use device = "cpu".

Return ONLY valid Python code. No markdown fences. No explanations. Start directly with import statements."""


def generate_training_code(config: ExperimentConfig, llm: ChatOpenAI) -> str:
    """Generate a PyTorch training script using the LLM."""
    prompt = CODE_GEN_PROMPT.format(
        dataset=config.dataset,
        model_architecture=config.model_architecture,
        optimizer=config.optimizer,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        metric_name=config.metric_name,
        task_type=config.task_type,
        num_classes=config.num_classes,
        input_dim=config.input_dim,
    )

    response = llm.invoke(prompt)
    if not isinstance(response.content, str):
        raise ValueError("LLM returned training code in an unsupported format.")
    code = response.content.strip()

    # Strip markdown code fences if the LLM wraps the output
    fenced_match = re.match(r"^```(?:python)?\s*\n?(.*?)\n?```\s*$", code, re.DOTALL | re.IGNORECASE)
    if fenced_match:
        code = fenced_match.group(1).strip()

    if not code:
        raise ValueError("LLM returned empty training code.")
    return code


def generate_config_yaml(config: ExperimentConfig) -> str:
    """Generate a YAML configuration file from ExperimentConfig."""
    config_dict = {
        "experiment": {
            "dataset": config.dataset,
            "model_architecture": config.model_architecture,
            "task_type": config.task_type,
        },
        "training": {
            "optimizer": config.optimizer,
            "learning_rate": config.learning_rate,
            "epochs": 1,
            "batch_size": config.batch_size,
        },
        "model": {
            "num_classes": config.num_classes,
            "input_dim": config.input_dim,
        },
        "evaluation": {
            "metric": config.metric_name,
            "reported_score": config.reported_score,
        },
        "seed": 42,
    }
    return yaml.dump(config_dict, default_flow_style=False, sort_keys=False)
