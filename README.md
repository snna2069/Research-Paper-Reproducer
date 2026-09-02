# Research Paper Reproduction Agent

Point it at a machine learning paper PDF and it'll try to reproduce the experiment for you. It reads the paper, pulls out the key experiment details, writes a PyTorch training script, runs it, and spits out a reproducibility report.

## How It Works

```
PDF Paper --> [Ingest & Embed] --> [RAG Extract Config] --> [Generate Code]
                                                                  |
                                                                  v
Report  <-- [Score & Report]  <-- [Evaluate]  <------  [Run Experiment]
```

1. **Paper Ingestion** - Pulls text out of the PDF, chunks it up, and loads it into a FAISS vector store
2. **Experiment Extraction** - Runs RAG queries against the paper to pull out structured details like dataset, model, optimizer, learning rate, metric, etc.
3. **Code Generation** - An LLM writes a complete PyTorch training script and YAML config based on what it found
4. **Experiment Runner** - Executes the generated training script in a subprocess
5. **Evaluation** - Compares the reproduced metric against what the paper actually reported
6. **Report Generation** - Writes a Markdown report with the extracted config, generated code, results, and reproducibility score

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your API key

```bash
cp .env.example .env
```

Open `.env` and paste in your chat provider API key. The default OpenAI-compatible setup uses OpenAI, but Groq works too (see the provider example below). Embeddings run locally and do not require an embedding API key.

### 3. Run it

```bash
python main.py --paper path/to/paper.pdf
```

## Usage

```
python main.py --paper <PDF_PATH> [OPTIONS]

Options:
  --paper        Path to the research paper PDF (required)
  --output-dir   Where to save outputs (default: ./output)
  --model        Which LLM to use (default: gpt-4o-mini)
  --base-url     API base URL if you're using a different provider (optional)
  --embedding-model
                 Local Hugging Face embedding model (default: all-MiniLM-L6-v2)
```

### Examples

```bash
# Basic
python main.py --paper papers/resnet.pdf

# Use GPT-4o for better extraction quality
python main.py --paper papers/resnet.pdf --model gpt-4o

# Save outputs to a custom directory
python main.py --paper papers/resnet.pdf --output-dir ./results/resnet

# Use a different provider
python main.py --paper papers/resnet.pdf --base-url https://api.groq.com/openai/v1 --model llama-3.3-70b-versatile
```

## Output

Everything lands in the `output/` folder (or wherever you point `--output-dir`):

| File | What it is |
|------|------------|
| `report.md` | Full reproducibility report |
| `train.py` | The generated PyTorch training script |
| `config.yaml` | Experiment config extracted from the paper |

## Project Structure

```
ResearchPaperReproducer/
├── main.py                 # Entry point and pipeline orchestrator
├── requirements.txt        # Dependencies
├── .env.example            # API key template
├── README.md
├── src/
│   ├── schemas.py          # Pydantic models (ExperimentConfig, ReproductionResult)
│   ├── ingestion.py        # PDF loading, chunking, FAISS embedding
│   ├── extractor.py        # RAG-based experiment extraction
│   ├── code_generator.py   # LLM-powered PyTorch code generation
│   ├── runner.py           # Subprocess experiment execution
│   ├── evaluator.py        # Reproducibility score computation
│   └── report.py           # Markdown report generation
└── output/                 # Generated outputs (gitignored)
```

## Architecture

### Schemas (`schemas.py`)

Three Pydantic models carry data through the pipeline:

- **ExperimentConfig** - everything extracted from the paper (dataset, model, optimizer, lr, metric, etc.)
- **ReproductionResult** - what came out of training (reproduced score, loss, success/failure)
- **ReproducibilityReport** - the full picture combining config, result, and score

### RAG Pipeline

1. PDF text is split into ~1000-character chunks with 200-char overlap
2. Chunks are embedded using OpenAI embeddings
3. FAISS indexes them for fast similarity search
4. The top 10 most relevant chunks are retrieved per query
5. The LLM synthesizes a structured JSON config from those chunks

### Code Generation

The generated training script:

- Uses random synthetic tensors (no dataset downloads needed)
- Builds a simplified PyTorch model inspired by the paper's architecture
- Trains for exactly 1 epoch with the extracted hyperparameters
- Prints the final metric in a parseable format

### Reproducibility Score

```
score = 100 * (1 - |reported - reproduced| / max(|reported|, |reproduced|))
```

Clamped between 0 and 100. A score of 100 means exact match; 0 means total divergence or a training failure.

## Configuration

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | API key for the OpenAI-compatible chat provider (required; Groq keys work) |
| `OPENAI_API_BASE` | Custom chat API base URL (optional) |
| `LOCAL_EMBEDDING_MODEL` | Hugging Face model used for local embeddings (optional) |

### Using a Different Provider

Any OpenAI-compatible chat API works. Embeddings remain local, so no provider-specific
embedding API is needed:

```bash
# Ollama running locally
python main.py --paper paper.pdf --base-url http://localhost:11434/v1 --model llama3

# Groq
OPENAI_API_KEY=gsk_your_groq_key
OPENAI_API_BASE=https://api.groq.com/openai/v1
python main.py --paper paper.pdf --model llama-3.3-70b-versatile

# Together AI
python main.py --paper paper.pdf --base-url https://api.together.xyz/v1 --model meta-llama/Llama-3-70b-chat-hf

# Azure OpenAI
python main.py --paper paper.pdf --base-url https://your-resource.openai.azure.com/
```

## Limitations

This is an MVP, not a true replication tool:

- **Synthetic data only** - real datasets aren't downloaded; random tensors are used instead
- **1 epoch** - training runs for a single epoch to keep things fast
- **Simplified models** - generated architectures are rough approximations
- **Score caveat** - the reproducibility score reflects structural feasibility, not exact numerical replication

## What's Next

If you want to push this further:

1. **Real datasets** - hook into HuggingFace Datasets or torchvision
2. **Full training runs** - train for the number of epochs the paper actually used
3. **Model registry** - map known architectures (ResNet, BERT, etc.) to real implementations
4. **Multi-agent orchestration** - use LangGraph for more complex agent workflows
5. **GPU support** - add multi-GPU training
6. **Cross-paper comparison** - run reproductions across multiple papers and compare

## License

MIT
