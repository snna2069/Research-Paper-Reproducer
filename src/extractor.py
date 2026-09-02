"""
ExperimentExtractorAgent

Uses RAG (retrieval from the paper's vector store) + LLM to extract
structured experiment configuration from a research paper.
"""

import json
import re

from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

from src.schemas import ExperimentConfig


EXTRACTION_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert ML research paper analyst. Based on the following excerpts from a research paper, extract the experimental details requested.

PAPER EXCERPTS:
{context}

TASK:
{question}

INSTRUCTIONS:
- Extract values that are explicitly stated in the paper.
- If a value is not explicitly stated, infer a reasonable default based on context.
- For model architecture, give a concise description (e.g., "3-layer CNN with BatchNorm" or "ResNet-18").
- For dataset, use the exact name mentioned (e.g., "CIFAR-10", "MNIST", "ImageNet").
- For metric, use the primary metric the paper reports results with.
- For reported_score, use the main/best result number from the paper.

Respond with ONLY a valid JSON object — no markdown fences, no explanation:
{{
    "dataset": "dataset name",
    "model_architecture": "concise model description",
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "epochs": 10,
    "batch_size": 32,
    "metric_name": "accuracy",
    "reported_score": 0.95,
    "task_type": "classification",
    "num_classes": 10,
    "input_dim": 784
}}""",
)

QUERY = (
    "Extract the key experimental settings from this research paper: "
    "the dataset name, model architecture, optimizer, learning rate, "
    "number of training epochs, batch size, primary evaluation metric name, "
    "the best reported score for that metric, whether the task is "
    "classification or regression, the number of output classes, "
    "and the input feature dimensionality."
)


def extract_experiment_config(
    vector_store: FAISS,
    llm: ChatOpenAI,
) -> ExperimentConfig:
    """
    Query the vector store with RAG to extract a structured ExperimentConfig.
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": 10})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": EXTRACTION_PROMPT},
    )

    result = qa_chain.invoke({"query": QUERY})
    raw_output = result["result"]

    config_dict = _parse_json_output(raw_output)

    # Sanitize numeric fields
    config_dict["learning_rate"] = float(config_dict.get("learning_rate", 0.001))
    config_dict["epochs"] = int(config_dict.get("epochs", 10))
    config_dict["batch_size"] = int(config_dict.get("batch_size", 32))
    config_dict["reported_score"] = float(config_dict.get("reported_score", 0.0))
    config_dict["num_classes"] = int(config_dict.get("num_classes", 10))
    config_dict["input_dim"] = int(config_dict.get("input_dim", 784))

    return ExperimentConfig(**config_dict)


def _parse_json_output(text: str) -> dict:
    """Parse JSON from LLM output, handling common formatting issues."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("LLM returned an empty extraction response.")

    # Prefer a fenced object when present; it can contain braces in string values.
    code_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE
    )
    if code_match:
        try:
            parsed = json.loads(code_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Direct parse
    try:
        parsed = json.loads(text.strip())
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Find JSON object in text
    json_match = re.search(
        r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL
    )
    if json_match:
        try:
            parsed = json.loads(json_match.group())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from LLM output:\n{text[:500]}")
