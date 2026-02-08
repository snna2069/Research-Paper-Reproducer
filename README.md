# Autonomous Research Paper Reproduction Agent

An AI-powered system that takes a machine learning research paper PDF and automatically attempts to reproduce the experiment using LLM agents, RAG, and PyTorch.

## How It Works

```
PDF Paper --> [Ingest & Embed] --> [RAG Extract Config] --> [Generate Code]
                                                                  |
                                                                  v
Report  <-- [Score & Report]  <-- [Evaluate]  <------  [Run Experiment]
```

1. **Paper Ingestion** — Extracts text from the PDF, chunks it, and builds a FAISS vector store
2. **Experiment Extraction** — Uses RAG queries against the paper to extract structured experiment details (dataset, model, optimizer, learning rate, metric, etc.)
3. **Code Generation** — An LLM generates a complete PyTorch training script and YAML config
4. **Experiment Runner** — Executes the generated training code in a sandboxed subprocess
5. **Evaluation** — Compares the reproduced metric against the paper's reported result
6. **Report Generation** — Produces a Markdown report with extracted config, generated code, results, and reproducibility score

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up API Key

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Run

```bash
python main.py --paper path/to/paper.pdf
```

## Usage

```
python main.py --paper <PDF_PATH> [OPTIONS]

Options:
  --paper        Path to research paper PDF (required)
  --output-dir   Output directory (default: ./output)
  --model        LLM model name (default: gpt-4o-mini)
  --base-url     OpenAI-compatible API base URL (optional)
```

### Examples

```bash
# Basic usage
python main.py --paper papers/resnet.pdf

# Use GPT-4o for higher quality extraction
python main.py --paper papers/resnet.pdf --model gpt-4o

# Custom output directory
python main.py --paper papers/resnet.pdf --output-dir ./results/resnet

# Use a different OpenAI-compatible provider
python main.py --paper papers/resnet.pdf --base-url https://api.together.xyz/v1
```

## Output

After running, the `output/` directory will contain:

| File | Description |
|------|-------------|
| `report.md` | Full reproducibility report in Markdown |
| `train.py` | Generated PyTorch training script |
| `config.yaml` | Experiment configuration in YAML |

## Project Structure

```
ResearchPaperReproducer/
├── main.py                 # CLI entry point and orchestrator
├── requirements.txt        # Python dependencies
├── .env.example            # API key template
├── README.md               # This file
├── src/
│   ├── __init__.py
│   ├── schemas.py          # Pydantic models (ExperimentConfig, ReproductionResult)
│   ├── ingestion.py        # PDF loading, chunking, FAISS embedding
│   ├── extractor.py        # RAG-based experiment detail extraction
│   ├── code_generator.py   # LLM-powered PyTorch code generation
│   ├── runner.py           # Subprocess experiment execution
│   ├── evaluator.py        # Reproducibility score computation
│   └── report.py           # Markdown report generation
└── output/                 # Generated outputs (gitignored)
```

## Architecture Details

### Schemas (`schemas.py`)

Pydantic models enforce structure throughout the pipeline:

- **ExperimentConfig** — Extracted paper details (dataset, model, optimizer, lr, metric, etc.)
- **ReproductionResult** — Training output (reproduced score, loss, success status)
- **ReproducibilityReport** — Complete report combining config, result, and score

### RAG Pipeline

The extraction agent uses Retrieval-Augmented Generation:

1. PDF text is split into ~1000-character chunks with 200-char overlap
2. Chunks are embedded using OpenAI embeddings
3. FAISS indexes the embeddings for fast similarity search
4. The top-10 most relevant chunks are retrieved for each query
5. An LLM synthesizes a structured JSON config from the retrieved context

### Code Generation

The LLM generates a self-contained PyTorch training script that:

- Uses synthetic random data (no dataset downloads needed)
- Builds a simplified version of the described model architecture
- Trains for 1 epoch with the extracted hyperparameters
- Outputs the evaluation metric in a parseable format

### Reproducibility Score

```
score = 100 * (1 - |reported - reproduced| / max(|reported|, |reproduced|))
```

Clamped to [0, 100]. A score of 100 means exact match; 0 means complete divergence or failure.

## Configuration

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Your OpenAI API key (required) |
| `OPENAI_API_BASE` | Custom API base URL (optional) |

### Swapping LLM Providers

Any OpenAI-compatible API works. Pass `--base-url` to point at a different provider:

```bash
# Ollama (local)
python main.py --paper paper.pdf --base-url http://localhost:11434/v1 --model llama3

# Together AI
python main.py --paper paper.pdf --base-url https://api.together.xyz/v1 --model meta-llama/Llama-3-70b-chat-hf

# Azure OpenAI
python main.py --paper paper.pdf --base-url https://your-resource.openai.azure.com/
```

## Limitations

This is an MVP designed to demonstrate the concept:

- **Synthetic data only** — Real datasets are not downloaded; random tensors are used
- **1 epoch** — Training runs for a single epoch to keep execution fast
- **Simplified models** — Generated architectures are approximations of the originals
- **Score interpretation** — The reproducibility score reflects structural feasibility, not true replication

## Extending This Project

To evolve this into a full reproduction system:

1. **Real datasets** — Add dataset downloaders (HuggingFace Datasets, torchvision, etc.)
2. **Full training** — Run for the paper's reported number of epochs
3. **Model registry** — Map common architectures (ResNet, BERT, etc.) to actual implementations
4. **Multi-agent orchestration** — Use LangGraph for more sophisticated agent workflows
5. **Hardware support** — Add GPU/multi-GPU training support
6. **Paper comparison** — Compare reproductions across multiple papers

## License

MIT
