# Conversational Stance Detection in Online Discussion Forums

Code, datasets and experimental results for a PhD research project on **conversational
stance detection** — automatically determining whether a message in an online discussion
agrees with, refutes, or remains neutral toward a target (a news story, a rumour or a
claim).

## Research context

Online social networks have become a major source of news and information, but they have
also intensified polarization in public debates, particularly around political topics.
Understanding users' stances in these environments is essential for analyzing how opinions
emerge and evolve, as well as for supporting tasks such as misinformation detection.

Most existing studies in stance detection rely on isolated texts and overlook the role of
**conversational context** — the surrounding discussion a message belongs to. This project
investigates approaches for conversational stance detection that:

- evaluate **prompt-engineering** techniques and **Instruction Fine-Tuning** of Large
  Language Models (LLMs) against traditional supervised methods;
- measure how different **degrees of contextual access** (full thread, only the target
  message, with/without intermediate stance labels, etc.) affect performance;
- handle **naturally imbalanced** datasets and **multilingual** scenarios (English,
  Arabic, Russian, Spanish);
- include the construction of **CoSt-BR**, a new Portuguese dataset designed to fill the
  gap of conversational stance resources for the language (see *Future work* below).

The experiments run on two RumourEval benchmark tasks (SemEval-2017 and SemEval-2019) and
on the multilingual Stanceosaurus corpus, spanning zero-shot prompting, chain-of-thought,
meta-learning prompts, LoRA SFT, GRPO, DSPy prompt optimization and encoder fine-tuning.

## Repository structure

```
.
├── Generate_Datasets/          Scripts that turn raw corpora into prompt/supervised datasets
│   ├── semeval-2017(rumoureval)/   Raw RumourEval 2017 → 5 JSON datasets
│   ├── rumour-eval-2019/           Raw RumourEval 2019 → 30 JSON variants
│   └── stanceosaurus/              Stanceosaurus corpus → 11 JSON files (prompts redacted)
│
├── Datasets/                   Generated dataset files (prompts + gold labels)
│   ├── SemEval 2017/           Training/test prompt files for the 2017 experiments
│   ├── SemEval 2019/           Training/test prompt variants for the 2019 experiments
│   └── Stanceosaurus/          English + Arabic/Russian/Spanish subsets (prompts redacted)
│
├── Models/                     Jupyter notebooks: training, prediction and analysis
│   ├── SemEval 2017/           Zero-shot / LoRA SFT experiments per base model
│   ├── SemEval 2019/           Zero-shot / LoRA SFT / GRPO / DSPy / encoder experiments
│   └── Stanceosaurus/          Same methodology on the multilingual corpus
│
└── Predictions/                Raw model predictions, one JSON per (model, variant)
    ├── SemEval 2017/
    ├── SemEval 2019/
    └── Stanceosaurus/          Redacted (tweet ids + label + prediction only)
```

## Pipeline

Every experiment follows the same pipeline, from raw corpus to metric tables:

```
Generate_Datasets/<dataset>/generate_datasets.py
        │  (raw corpus → JSON prompt/supervised datasets)
        ▼
Datasets/<dataset>/                    ← dataset files (prompts + gold labels)
        │
        ▼
Models/<dataset>/<Model>/<Variant>/    ← train + predict notebooks
        │  (zero-shot and/or after LoRA SFT / GRPO)
        ▼
Predictions/<dataset>/*.json           ← raw model predictions
        │
        ▼
Models/<dataset>/Compare Results*.ipynb →  macro-F1 tables, Cohen's Kappa matrix
```

1. **Generate_Datasets** – each subfolder contains a single `generate_datasets.py` script
   that reads the raw corpus (RumourEval 2017/2019 archives, or Stanceosaurus Excel
   files), builds the conversation graphs, renders one prompt per target message and
   writes the JSON datasets into `Datasets/`.
2. **Datasets** – the output of the generation scripts. Each file maps a tweet id to a
   `{prompt, label}` entry. The prompt variants encode different degrees of contextual
   access (full conversation, only the first message, with/without per-reply stance
   lines, only the current message, etc.).
3. **Models** – Jupyter notebooks that load the dataset files, fine-tune open models
   (unsloth LoRA SFT, GRPO) or call API/llama.cpp-served models, generate one label per
   prompt and write raw predictions.
4. **Predictions** – the raw model outputs; the comparison notebooks parse them and
   produce the classification reports (per-class P/R/F1, accuracy, macro-F1 ranking) and
   Cohen's Kappa agreement matrices.

## Datasets

| Dataset | Task | Languages | Classes |
| --- | --- | --- | --- |
| [SemEval 2017 (RumourEval)](Datasets/SemEval%202017) | Stance of a tweet towards a rumourous news thread | English (Twitter) | `support`, `deny`, `query`, `comment` |
| [SemEval 2019 (RumourEval)](Datasets/SemEval%202019) | Stance of a message in a rumour conversation | English (Twitter + Reddit) | `support`, `deny`, `query`, `comment` |
| [Stanceosaurus](Datasets/Stanceosaurus) | Stance of a tweet towards a news claim | English, Arabic, Russian, Spanish | `Supporting`, `Refuting`, `Querying`, `Discussing`, `Irrelevant` |

Both RumourEval tasks provide conversations with gold stance labels; Stanceosaurus
additionally links each thread to the news claim (misinformation) it discusses.

## Folder details

### Generate_Datasets/

Contains one subfolder per dataset with a `generate_datasets.py` script, a
`requirements.txt` and its own README documenting the generated files, the raw-data
download/preparation steps and reproducibility settings:

- [`semeval-2017(rumoureval)`](Generate_Datasets/semeval-2017(rumoureval)/README.md) –
  generates the 5 JSON files used by the 2017 experiments (old prompt, CoT prompt and
  meta-learning prompt variants).
- [`rumour-eval-2019`](Generate_Datasets/rumour-eval-2019/README.md) – generates the 30
  JSON files used by the 2019 experiments (old/new prompt templates and their
  context-ablation variants, plus supervised files for encoder models).
- [`stanceosaurus`](Generate_Datasets/stanceosaurus/README.md) – generates the 11 JSON
  files for the English claim variant and the Arabic/Russian/Spanish subsets. The raw
  corpus is not public: it is rebuilt from the Stanceosaurus repo + Twitter API.

### Datasets/

Holds the generated data used by the notebooks in `Models/`. Each subfolder is documented
in the corresponding `Models/<dataset>/README.md` (file listing, item counts and label
distributions, prompt-template semantics). The Stanceosaurus files are **redacted** (the
`prompt` field is stripped) because the corpus is not publicly available.

### Models/

Jupyter notebooks organized per dataset and per base model. Each dataset folder has its
own README with the task definition, the pipeline, notebook-name conventions and the
external prerequisites (API keys in `~/tokens.json`, trained adapters in a
`Trained Models/` folder outside the repo):

- [`SemEval 2017`](Models/SemEval%202017/README.md) – Gemini, Gemma, Llama 3/3.1/3.2,
  Mistral 7B, GPT-4o, Phi-4, Qwen 2.5/3, Zephyr; `Compare Results - 2017.ipynb`.
- [`SemEval 2019`](Models/SemEval%202019/README.md) – the largest experimental matrix:
  Gemma 3, Gemini, DeepSeek-R1-Distill, Qwen 2.5/3, Llama 3.1/3.2, Mistral 7B (incl. GRPO
  and DSPy variants), GPT-4o + Batch API, GPT-OSS, Phi-4, ModernBERT encoder
  fine-tuning, plus the analysis notebooks (`Compare Results - 2019*.ipynb`,
  `Create reasoning.ipynb`, token-count statistics, etc.).
- [`Stanceosaurus`](Models/Stanceosaurus/README.md) – GPT-OSS, Gemma 3, Mistral 7B and
  Phi-4 experiments on the claim variant and the `_only_first` (no-context) ablation,
  including cross-lingual prediction on Arabic/Russian/Spanish subsets.

### Predictions/

Raw model outputs, one JSON file per (model, prompt variant, training mode) run. The
comparison notebooks in `Models/` load every file in the matching folder, parse the raw
answer (including verbose chain-of-thought and JSON outputs) back into a label, and
compute the metrics. Stanceosaurus predictions are redacted to `{label, prediction}`.

## Reproducibility notes

- The RumourEval corpora must be downloaded from their official sources (links in each
  `Generate_Datasets/*/README.md`); the Stanceosaurus corpus must be rebuilt from the
  Stanceosaurus repo and a Twitter API key.
- The generation scripts use `random.seed(0)` and iterate over Python sets; run them with
  a fixed `PYTHONHASHSEED` (documented per script) for byte-identical output.
- Trained LoRA adapters and API keys are **not** committed; notebooks reference
  `Trained Models/` and `~/tokens.json` relative to the machine they ran on.
- Files containing the Stanceosaurus `prompt` field must never be committed.

## The Portuguese dataset: CoSt-BR

The **CoSt-BR** dataset — a new Portuguese corpus for conversational stance detection,
built to address the lack of contextual stance resources for the language — and its
experiments are developed in the scope of this thesis and live in a **separate
repository**:

> https://github.com/felipepenhorate/cost-br

Preliminary analyses of CoSt-BR reveal unique challenges for Portuguese (higher ambiguity
in certain classes and annotator variability), which impose a realistic upper bound on
model performance.

## References

- SemEval-2017 Task 8: RumourEval — Determining rumour veracity and support for rumours.
  https://alt.qcri.org/semeval2017/task8/
- SemEval-2019 Task 8: Fact checking in community question answering forums.
  https://figshare.com/articles/dataset/RumourEval_2019_data/8845580
- Stanceosaurus: Classifying stance towards multilingual misinformation.
  https://github.com/JonathanQZheng/Stanceosaurus
