# LLM Robustness Project

A research pipeline for evaluating how instruction-tuned language models behave under light input perturbations across two tasks:

- **Question answering** on **RepliQA**
- **Summarization** on **XSum**

The repository contains dataset snapshots, perturbed variants, raw model predictions, aggregate results, and report-ready visualizations. The workflow is designed to measure how much model quality changes when the input is modified by realistic noise such as typos, random token insertion, and paraphrasing.

## Project Goals

This project studies **robustness** rather than benchmark performance alone. It compares model behavior on:

- **clean inputs**
- **perturbed inputs**
- **multiple perturbation seeds** for stability analysis

The current configuration evaluates:

- `deepseek-ai/deepseek-llm-7b-chat` (`deepseek-7b-chat`)
- `mistralai/Mistral-7B-Instruct-v0.2` (`mistral-7b`)

with the following perturbation types:

- `typo_swap`
- `random_insert`
- `paraphrase`

## Repository Structure

```text
.
├── config/
│   └── experiment_config.yaml      # Main experiment configuration
├── data/
│   ├── raw/                        # Clean sampled datasets
│   └── perturbed/                  # Perturbed variants + manifest
├── report_assets/                  # Publication/report-ready plots and summary CSVs
├── results/
│   ├── full_results.csv            # Per-example evaluation results
│   ├── summary_stats.csv           # Aggregate robustness summary
│   ├── plots/                      # Generated analysis figures
│   └── raw_predictions/            # Saved model predictions per condition
├── scripts/
│   ├── download_datasets.py        # Download and sample source datasets
│   ├── generate_perturbations.py   # Create perturbed QA/XSum inputs
│   ├── generate_plots.py           # Build summary plots/tables from results
│   └── run_inference.py            # Batched inference with checkpointing
├── src/
│   ├── evaluation.py               # EM, F1, ROUGE-1 and scoring utilities
│   ├── models.py                   # Hugging Face model wrapper
│   ├── perturbations.py            # Perturbation implementations
│   └── utils.py                    # Config loading and seed utilities
└── llm_robustness.ipynb            # Notebook workflow / experiment driver
```

## Experimental Setup

See the [config file](config/experiment_config.yaml) for full configuration
### Tasks

#### 1. Question Answering
- Dataset: **RepliQA**
- Local file: `data/raw/qa.json`
- Sample count in config: `500`
- Primary metric: **Exact Match**
- Additional metric: **F1`

Each QA example includes:

- `context`
- `question`
- `answer`

#### 2. Summarization
- Dataset: **XSum**
- Local file: `data/raw/xsum.json`
- Sample count in config: `500`
- Primary metric: **ROUGE-1**

Each summarization example includes:

- `document`
- `summary`

### Perturbations

The perturbation pipeline creates modified copies of the model input while preserving the underlying task target.

#### `typo_swap`
Introduces word-level noise using a configurable swap probability.

```yaml
typo_swap:
  word_swap_prob: 0.05
```

#### `random_insert`
Injects random vocabulary items into the text.

```yaml
random_insert:
  num_words: [2, 3]
  vocab: [blah, xyz, randomword, insert]
```

#### `paraphrase`
Rewrites input text using a paraphrasing model.

```yaml
paraphrase:
  model: eugenesiow/bart-paraphrase
  temperature: 0.7
```

### Stability Seeds

The current experiment uses the following perturbation seeds:

- `101`
- `102`
- `103`

These seeds are used to create multiple perturbed variants for each perturbation type.

## Configuration

All experiment settings live in [`config/experiment_config.yaml`](config/experiment_config.yaml).


## How to Run

The requested execution flow for this repository is:

1. set up the Python environment
2. run the notebook (Needs GPU else it takes many hours to complete)
3. run `scripts/generate_plots.py`

### 1. Set up the environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch transformers datasets pandas matplotlib seaborn pyyaml tqdm rouge-score nltk sentencepiece accelerate jupyter ipykernel
```

Optional first-time NLTK setup, if your environment requires tokenizer data downloads:

```bash
python -c "import nltk; nltk.download('punkt')"
```

### 2. Run the notebook

Start Jupyter:

```bash
jupyter notebook
```

Then open `llm_robustness.ipynb` and run the notebook cells in order.

The notebook is the main experiment driver in this repository. It is expected to orchestrate the end-to-end experiment logic, including loading config, running model inference, evaluating outputs, and producing the results consumed by the plotting script.

### 3. Generate plots

After the notebook has produced the experiment results, run:

```bash
python scripts/generate_plots.py --input results/full_results.csv --output-dir report_assets
```

This writes the final PNG/PDF figures and summary CSV files into `report_assets/`.


## Reproducibility Notes

- Global random seed: `42`
- Perturbation seeds: `101`, `102`, `103`
- Dataset sample size per task: `500`
- Inference checkpointing: every `50` samples
- Batch size: `32`

To improve reproducibility further, consider adding:
- a `requirements.txt` or `pyproject.toml`
- explicit CUDA / PyTorch version notes
- saved prompt templates
- a dedicated end-to-end runner script
- environment variable documentation for Hugging Face authentication if gated models are used

## Known Gaps / Caveats

A few repository details suggest this project is still research-oriented rather than fully productized:

1. **No dependency lockfile**
   - environment recreation is approximate

2. **Notebook-driven orchestration**
   - some experiment logic likely lives in `llm_robustness.ipynb`

3. **Download script may need review**
   - `scripts/download_datasets.py` appears to call `download_repliqa(...)` with arguments in an order that should be double-checked before rerunning from scratch

4. **Model access requirements**
   - some Hugging Face models may require local resources, GPU memory, or authentication depending on environment

## Suggested Next Improvements

Recommended repository improvements:

- add `requirements.txt`
- add a single `run_experiment.py` entrypoint
- document prompt formats for each task
- add unit tests for perturbations and evaluation
- log hardware/runtime metadata with each run
- add CLI flags for subsets of models, tasks, and perturbations

## Citation / Attribution

Datasets and pretrained models used in this project come from their respective Hugging Face and upstream providers:

- RepliQA / ServiceNow
- XSum
- DeepSeek
- Mistral AI
- paraphrase model authors as configured

Please cite the original datasets and model providers if you use this repository in a report or publication.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch transformers datasets pandas matplotlib seaborn pyyaml tqdm rouge-score nltk sentencepiece accelerate jupyter ipykernel
jupyter notebook
python scripts/generate_plots.py --input results/full_results.csv --output-dir report_assets
```

### Hardware and Inference Configuration

| Component | Specification |
|-----------|---------------|
| **Platform** | Google Colab |
| **GPU** | NVIDIA A100-SXM4-80GB (single) |
| **CUDA Version** | 13.0 |
| **Framework** | Hugging Face Transformers |
| **Quantization** | 4-bit (using `BitsAndBytesConfig`) |
| **Device Mapping** | `device_map="auto"` |
| **Decoding** | Deterministic (`temperature = 0.0`) |
| **Max New Tokens** | 150 |
| **Batch Size** | 32 |
| **Global Random Seed** | 42 |
| **Perturbation Seeds** | 101, 102, 103 |


## Cititaion
<pre>
@techreport{longho2026llmrobustness,
  author       = {Longho Bernard Che},
  title        = {Stability and Performance Degradation of Large Language Models Under Paraphrase, Typo-Based Noise, and Distractor Insertion},
  institution  = {University of Central Florida, Department of Electrical and Computer Engineering},
  year         = {2026},
  address      = {Orlando, Florida, USA},
  note         = {CAP6640 Course project report}
}
</pre>

Cite the repository
<pre>
@misc{longho2026llmrobustnesscode,
  author       = {Longho Bernard Che},
  title        = {Code for: Stability and Performance Degradation of Large Language Models Under Paraphrase, Typo-Based Noise, and Distractor Insertion},
  year         = {2026},
  howpublished = {\url{https://github.com/blongho/llm-robustness}},
  note         = {GitHub repository, publicly available}
}
</pre>


## License

This project is released under the [**MIT License**](LICENSE).