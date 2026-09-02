#!/usr/bin/env python3
"""
Autonomous Research Paper Reproduction Agent

Takes a machine learning research paper PDF and attempts to reproduce
the experiment automatically using RAG + LLM agents + PyTorch.

Usage:
    python main.py --paper paper.pdf
    python main.py --paper paper.pdf --output-dir ./results --model gpt-4o
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from src.ingestion import ingest_paper
from src.extractor import extract_experiment_config
from src.code_generator import generate_training_code, generate_config_yaml
from src.runner import run_experiment
from src.evaluator import compute_reproducibility_score
from src.report import generate_report


BANNER = """
============================================================
   Autonomous Research Paper Reproduction Agent
============================================================
"""


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce ML experiments from research papers automatically."
    )
    parser.add_argument(
        "--paper",
        required=True,
        help="Path to the research paper PDF",
    )
    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Directory for generated outputs (default: ./output)",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="LLM model name (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible API base URL (optional)",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        help="Local Hugging Face embedding model (default: all-MiniLM-L6-v2)",
    )
    args = parser.parse_args()

    load_dotenv()

    # --- Validate input ---
    paper_path = Path(args.paper)
    if not paper_path.is_file():
        print(f"Error: PDF not found at '{args.paper}'")
        return 1
    if not paper_path.suffix.lower() == ".pdf":
        print(f"Warning: File does not have .pdf extension: {args.paper}")

    if not os.getenv("OPENAI_API_KEY"):
        print(
            "Error: OPENAI_API_KEY is not set. Copy .env.example to .env and "
            "add your API key, or configure it in the environment."
        )
        return 1

    print(BANNER)

    # --- Initialize LLM + Embeddings ---
    llm_kwargs = {"model": args.model, "temperature": 0.1}
    base_url = args.base_url or os.getenv("OPENAI_API_BASE")
    if base_url:
        llm_kwargs["base_url"] = base_url

    llm = ChatOpenAI(**llm_kwargs)
    print(f"  Loading local embedding model: {args.embedding_model}")
    embeddings = HuggingFaceEmbeddings(
        model_name=args.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )

    # =========================================================
    # STEP 1: Paper Ingestion
    # =========================================================
    print("[1/6] Ingesting paper...")
    vector_store, _ = ingest_paper(str(paper_path), embeddings)

    # =========================================================
    # STEP 2: Experiment Extraction (RAG)
    # =========================================================
    print("\n[2/6] Extracting experiment configuration...")
    config = extract_experiment_config(vector_store, llm)
    print(f"  Dataset:      {config.dataset}")
    print(f"  Model:        {config.model_architecture}")
    print(f"  Optimizer:    {config.optimizer} (lr={config.learning_rate})")
    print(f"  Epochs:       {config.epochs}")
    print(f"  Batch Size:   {config.batch_size}")
    print(f"  Metric:       {config.metric_name} = {config.reported_score}")
    print(f"  Task:         {config.task_type}")

    # =========================================================
    # STEP 3: Code Generation
    # =========================================================
    print("\n[3/6] Generating PyTorch training code...")
    training_code = generate_training_code(config, llm)
    config_yaml = generate_config_yaml(config)
    print(f"  Generated train.py  ({len(training_code):,} chars)")
    print(f"  Generated config.yaml")

    # =========================================================
    # STEP 4: Experiment Execution
    # =========================================================
    print("\n[4/6] Running mock experiment (1 epoch, synthetic data)...")
    result = run_experiment(
        training_code, config_yaml, config, args.output_dir
    )

    # =========================================================
    # STEP 5: Evaluation
    # =========================================================
    print("\n[5/6] Evaluating reproducibility...")
    score = compute_reproducibility_score(config, result)
    print(f"  Reproducibility Score: {score}/100")

    # =========================================================
    # STEP 6: Report Generation
    # =========================================================
    print("\n[6/6] Generating report...")
    generate_report(
        config=config,
        result=result,
        reproducibility_score=score,
        training_code=training_code,
        config_yaml=config_yaml,
        paper_path=str(paper_path),
        output_dir=args.output_dir,
    )

    report_path = Path(args.output_dir) / "report.md"
    print(f"  Report saved to: {report_path}")

    # --- Final Summary ---
    print("\n" + "=" * 60)
    print("  REPRODUCTION COMPLETE")
    print("=" * 60)
    if result.success:
        print(f"  Metric ({config.metric_name}):")
        print(f"    Reported:   {config.reported_score}")
        print(f"    Reproduced: {result.reproduced_score:.4f}")
    else:
        print(f"  Training failed: {result.error_message}")
    print(f"  Score:  {score}/100")
    print(f"  Report: {report_path.resolve()}")
    print(f"  Code:   {(Path(args.output_dir) / 'train.py').resolve()}")
    print(f"  Config: {(Path(args.output_dir) / 'config.yaml').resolve()}")
    print("=" * 60)

    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
