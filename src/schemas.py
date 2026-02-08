"""Pydantic models for structured data throughout the pipeline."""

from pydantic import BaseModel, Field
from typing import Optional


class ExperimentConfig(BaseModel):
    """Structured experiment configuration extracted from a research paper."""

    dataset: str = Field(description="Name of the dataset used")
    model_architecture: str = Field(description="Model architecture description")
    optimizer: str = Field(default="Adam", description="Optimizer used")
    learning_rate: float = Field(default=0.001, description="Learning rate")
    epochs: int = Field(default=10, description="Number of training epochs reported")
    batch_size: int = Field(default=32, description="Training batch size")
    metric_name: str = Field(default="accuracy", description="Primary evaluation metric")
    reported_score: float = Field(description="Score reported in the paper")
    task_type: str = Field(
        default="classification",
        description="Task type: classification or regression",
    )
    num_classes: int = Field(default=10, description="Number of output classes")
    input_dim: int = Field(default=784, description="Input feature dimension")


class ReproductionResult(BaseModel):
    """Result from running the reproduced experiment."""

    reproduced_score: float = Field(description="Score achieved by reproduction")
    metric_name: str = Field(description="Name of the evaluation metric")
    training_loss: float = Field(description="Final training loss")
    success: bool = Field(default=True, description="Whether training completed")
    error_message: Optional[str] = Field(
        default=None, description="Error message if training failed"
    )


class ReproducibilityReport(BaseModel):
    """Complete reproducibility report."""

    experiment_config: ExperimentConfig
    reproduction_result: Optional[ReproductionResult] = None
    reproducibility_score: float = Field(description="Score from 0-100")
    generated_code: str = ""
    generated_config: str = ""
    report_markdown: str = ""
