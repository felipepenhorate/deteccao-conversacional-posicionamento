# Models/Stanceosaurus

Experiments that run stance-classification predictions on the Stanceosaurus
data prepared in [`Datasets/Stanceosaurus`](../../Datasets/Stanceosaurus).

## Task

Stance classification on multilingual tweet conversations about news claims
(misinformation): given a conversation thread discussing a claim, classify the
stance of the target message into one of five classes:

| Label        | Meaning                                                      |
| ------------ | ------------------------------------------------------------ |
| `Supporting` | Message agrees with the claim / supports it.                 |
| `Refuting`   | Message disagrees with the claim / argues against it.        |
| `Querying`   | Message asks for new information or additional details.      |
| `Discussing` | Message discusses the claim without taking a clear side.     |
| `Irrelevant` | Message is off-topic / unrelated to the claim.               |

Metrics used throughout: per-class precision/recall/F1, accuracy, **macro-F1**
(ranking metric) and **Cohen's Kappa** (model-vs-model agreement and
model-vs-gold agreement).

## Pipeline

```
Generate_Datasets/stanceosaurus/generate_datasets.py
        │  (Stanceosaurus corpus → JSON prompt datasets)
        ▼
Datasets/Stanceosaurus/                     ← dataset files (prompts redacted)
        │
        ▼
Models/Stanceosaurus/<Model>/<Variant>/     ← this folder (train + predict notebooks)
        │  (zero-shot and/or after LoRA SFT)
        ▼
Predictions/Stanceosaurus/*.json            ← raw model predictions
        │
        ▼
Models/Stanceosaurus/Compare Results - Stance*.ipynb  →  metrics tables
```

Typical notebook flow:

1. **Train** (`*_train_sft*.ipynb`): load `Datasets/Stanceosaurus/to_train_prompts_stanceosaurus_claim*.json`,
   format as instruction data, fine-tune with **unsloth LoRA SFT**, and save
   the adapter to `Trained Models/Stanceosaurus/` (outside this repo).
2. **Predict** (`*_pred*.ipynb`): load the matching
   `Datasets/Stanceosaurus/prompt_eval_stanceosaurus_claim*.json`, generate a
   label per prompt (zero-shot, or with the trained LoRA adapter), parse the
   answer word (`Supporting` / `Refuting` / `Querying` / `Discussing` /
   `Irrelevant`), and write `Predictions/Stanceosaurus/<name>.json`.

## Dataset files used

Every prompt file is a dict `{tweet_id: {"prompt": ..., "label": ...}}`. The
`claim` variant shows the full conversation plus the claim; the `_only_first`
variant shows only the target message. The language subsets translate the same
examples (Arabic / Russian / Spanish).

| File | Items |
| --- | --- |
| `to_train_prompts_stanceosaurus_claim.json` | 15,934 |
| `to_train_prompts_stanceosaurus_claim_only_first.json` | 15,934 |
| `prompt_eval_stanceosaurus_claim.json` | 4,748 |
| `prompt_eval_stanceosaurus_claim_only_first.json` | 4,748 |
| `prompt_eval_stanceosaurus_claim_arabic(.only_first).json` | 4,009 |
| `prompt_eval_stanceosaurus_claim_russian(.only_first).json` | 1,906 |
| `prompt_eval_stanceosaurus_claim_spanish(.only_first).json` | 1,891 |

Supervised (non-prompt) files for encoder-style models, one entry per tweet
with `label` and `message_index` (conversation text redacted):

| File | Items | Label distribution (S / R / Q / D / I) |
| --- | --- | --- |
| `stanceosaurus_supervised_train.json` | 15,934 | 1,956 / 817 / 245 / 6,714 / 6,202 |
| `stanceosaurus_supervised_test.json` | 4,748 | 592 / 270 / 54 / 2,159 / 1,673 |

Some notebooks (GPT-OSS, Gemma news-variant, `Phi_14B_train_sft.ipynb`) still
reference the earlier non-claim dataset files (`prompt_eval_stanceosaurus.json`,
`prompt_eval_stanceosaurus_fixed.json`, `to_train_prompts_stanceosaurus.json`);
those are not part of the current `Datasets/Stanceosaurus` set (only the claim
variants remain), so point the notebooks at the claim files before re-running.

> **Redacted data and results**: the Stanceosaurus corpus is not publicly
> available, so the dataset and the results committed in this repository are
> redacted. Prompt and conversation texts have been removed from every committed
> file in `Datasets/Stanceosaurus` (entries keep only the tweet id and its
> `label`, plus `message_index` in the supervised files), `Predictions/Stanceosaurus`
> (entries keep `label` and `prediction`) and this folder (including printed
> prompts in notebook outputs).
>
> To reproduce the experiments, you must generate the full data yourself: clone
> https://github.com/JonathanQZheng/Stanceosaurus, fetch the tweet texts with a
> Twitter API key, build the Excel files described in
> [`Generate_Datasets/stanceosaurus/README.md`](../../Generate_Datasets/stanceosaurus/README.md)
> and run its `generate_datasets.py` to recreate the prompt files, and then run
> the train/predict notebooks to produce the predictions. Do not commit files
> that contain the `prompt` field to this repository.

## Folder structure

### Top-level analysis notebooks

| File | Purpose |
| --- | --- |
| `Compare Results - Stance.ipynb` | Loads all `Predictions/Stanceosaurus/*.json`, prints per-model classification reports with macro-F1 ranking. |
| `Compare Results - Stance Only First.ipynb` | Same for the only-first-message predictions (reads `Predictions/Stanceosaurus/`, filters to the `*_only_first` files). |
| `Example per Class.ipynb` | Label distribution of the supervised train/test files. |

### Notebook name conventions

- `*_train_sft*.ipynb` – LoRA SFT training on `to_train_prompts_stanceosaurus_claim*.json`.
- `*_pred*.ipynb` – zero-shot prediction on `prompt_eval_stanceosaurus_claim*.json`.
- `*_pred_SFT*.ipynb` – prediction **with** the trained adapter (`Trained Models/Stanceosaurus/...`).
- `Only First/` subfolder – same experiments on the `*_only_first` datasets
  (only the target message is shown, no full conversation).

### Model subfolders

| Folder | Base model | What it contains |
| --- | --- | --- |
| `GPT-OSS` | `unsloth/gpt-oss-20b` (llama.cpp server) | Zero-shot prediction through a local llama.cpp server; reads `prompt_eval_stanceosaurus.json`, writes `Predictions/Stanceosaurus/gpt-oss-llama-cpp.json`. |
| `Gemma 3/4B` | `unsloth/gemma-3-4b-it-unsloth-bnb-4bit` | SFT train/predict on the news variant (`to_train_prompts_stanceosaurus.json` → adapter `gemma_3_4b_sft`, `prompt_eval_stanceosaurus_fixed.json`) and on the claim variant (adapter `gemma_3_4b_sft_claim`); one stock unsloth tutorial notebook (`Gemma_4B_Example.ipynb`). |
| `Mistral 7b` | `unsloth/mistral-7b-instruct-v0.3-bnb-4bit` | Zero-shot (`mistral_claim.json`) and SFT train/predict (`mistral_sft_claim.json`, adapter `mistral_claim`) on the claim variant, plus SFT predictions on the Arabic/Russian/Spanish subsets; `Only First/` holds the same matrix on the `*_only_first` datasets (adapter `mistral_claim_only_first`). |
| `Phi 14B` | `unsloth/Phi-4` | Zero-shot (`phi-4_claim.json`) and SFT train/predict (`phi-4_sft_claim.json`, adapter `phi-4_claim`) on the claim variant, plus SFT predictions on Arabic/Russian/Spanish; `Only First/` has the same matrix on `*_only_first` (adapter `phi-4_claim_only_first`). `Phi_14B_train_sft.ipynb` trains the news-variant adapter. |

### Prediction files

All prediction files are `{tweet_id: {label, prediction}}` (prompt text
redacted), written by the notebooks above into `Predictions/Stanceosaurus/`.
Naming scheme: `{model}_[sft_]claim[_language][_only_first].json`

- `{model}` ∈ `mistral`, `phi-4` (Gemma and GPT-OSS predictions are not committed).
- `_sft` present = prediction with the trained LoRA adapter; absent = zero-shot.
- `_language` ∈ `arabic` / `russian` / `spanish` (default English).
- `_only_first` = only-first-message variant.

## External prerequisites

- Trained LoRA adapters: `Trained Models/Stanceosaurus/` (absolute path on the
  machine, e.g. `/home/penhfel/github/Trained Models/Stanceosaurus/`, outside
  this repo): `mistral_claim`, `mistral_claim_only_first`, `phi-4_claim`,
  `phi-4_claim_only_first`, `gemma_3_4b_sft`, `gemma_3_4b_sft_claim`.
- `GPT-OSS/Predict Stanceosaurus Llama Cpp.ipynb` expects a local llama.cpp
  server (OpenAI-compatible) serving the GPT-OSS GGUF model.
