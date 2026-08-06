# Models/SemEval 2017 (RumourEval 2017)

Experiments that run stance-classification predictions on the SemEval-2017 data
prepared in [`Datasets/SemEval 2017`](../../Datasets/SemEval%202017).

## Task

Rumour stance classification (SemEval-2017 Task 8): given a conversation thread
about a news story, classify the stance of the target message into one of four
classes:

| Label    | Meaning                                                        |
| -------- | -------------------------------------------------------------- |
| `support`| Message agrees with the news / with the first message.         |
| `deny`   | Message disagrees or questions the validity of the news.       |
| `query`  | Message asks for new information or additional details.        |
| `comment`| Message adds no new information and takes no stance.           |

Metrics used throughout: per-class precision/recall/F1, accuracy, **macro-F1**
(ranking metric) and **Cohen's Kappa** (model-vs-model agreement and
model-vs-gold agreement).

## Pipeline

```
Generate_Datasets/semeval-2017(rumoureval)/generate_datasets.py
        │  (raw RumourEval 2017 corpus → 5 JSON datasets)
        ▼
Datasets/SemEval 2017/                      ← dataset files
        │
        ▼
Models/SemEval 2017/<Model>/<Variant>/      ← this folder (train + predict notebooks)
        │  (zero-shot and/or after LoRA SFT)
        ▼
Predictions/SemEval 2017/*.json             ← raw model predictions
        │
        ▼
Models/SemEval 2017/Compare Results - 2017.ipynb  →  Kappa.xlsx
```

Typical notebook flow:

1. **Train** (`*_train_SFT*.ipynb`): load `Datasets/SemEval 2017/to_train_prompts*.json`,
   format as instruction data, fine-tune with **unsloth LoRA SFT** (Alpaca-style
   formatting), and save the adapter to `Trained Models/SemEval 2017/` or
   `Tests/outputs/` (both outside this repo).
2. **Predict** (`*_pred*.ipynb`): load the matching
   `Datasets/SemEval 2017/prompt_eval*.json`, generate a label per prompt
   (zero-shot, or with the trained LoRA adapter), and write
   `Predictions/SemEval 2017/<name>.json`.

## Dataset files used

Every file is a dict `{tweet_id: {"prompt": ..., "label": ...}}`. All files
produced by `Generate_Datasets/semeval-2017(rumoureval)/generate_datasets.py`.

| File | Items | Label distribution (support / deny / query / comment) |
| --- | --- | --- |
| `to_train_prompts.json` | 4,512 | 909 / 343 / 357 / 2,903 |
| `to_train_prompts_metalearning.json` | 4,512 | same items, different prompt template |
| `prompt_eval.json` | 1,049 | 94 / 71 / 106 / 778 |
| `prompt_eval_cot.json` | 1,049 | same tweet IDs as `prompt_eval.json`, CoT template |
| `prompt_eval_metalearning.json` | 1,049 | same tweet IDs, metalearning template |

Prompt templates:

| Template | Meaning |
| --- | --- |
| *(no suffix)* | "Old" prompt: conversation summary with per-message stance lines (`X wants to support the article`...), question ends with `A:`. |
| `_cot` | Researcher-role prompt ("You are a researcher...") asking for step-by-step reasoning, output as a JSON `{"explanation": ..., "stance": ...}`. |
| `_metalearning` | "You are evaluating a Twitter conversation" prompt template. |

There is no `requirements.txt` in this folder (unlike SemEval 2019); the
notebooks use the same environment as the 2019 experiments.

## Folder structure

### Top-level analysis notebooks

| File | Purpose |
| --- | --- |
| `Compare Results - 2017.ipynb` | Loads all `Predictions/SemEval 2017/*.json` files (each `{tweet_id: {prompt, label, prediction}}`, 1,049 entries), parses the raw answers with `get_parsed_predictions` (substring matching: comment / deny / support / query), prints the per-model classification report with macro-F1 ranking, and computes the Cohen's Kappa matrix (written to `Kappa.xlsx`). |
| `Kappa.xlsx` | Output target of the comparison notebook (contains the Kappa matrix headers). |

Prediction files contain the raw model text (including verbose chain-of-thought
and JSON outputs); the substring parser recovers the label. Files whose output
could not be parsed score ~0 raw accuracy, and `gemini_pro_1_0.json` contains
67 `"Blocked prediction"` entries — all handled by the parser.

### Notebook name conventions

- `*_train_SFT*.ipynb` – LoRA SFT training on `to_train_prompts.json`
  (CoT variants train on the external `Reasoning Generator/reasoning_training-phi-4.json`).
- `*_pred*.ipynb` – zero-shot prediction on `prompt_eval.json` (or the `_cot` /
  `_metalearning` variants).
- `*_pred_SFT*.ipynb` – prediction **with** the trained adapter
  (`Trained Models/SemEval 2017/...`).
- `*_Old_Prompt*` / `*_old_prompt*` – prediction with the original prompt
  template on `prompt_eval.json`.
- `*_reflection*` / `*_cot*` – train/predict on the reflection / CoT templates.

### Model subfolders

| Folder | Base model | What it contains |
| --- | --- | --- |
| `Gemini` | `gemini-1.0-pro` (API) | Zero-shot prediction. |
| `Gemma` | `google/gemma-2b` (HF) | Unsloth SFT tutorial + zero-shot prediction (`Gemma Study`). |
| `Gemma 3` | Gemma-3 12B through a local llama.cpp server (OpenAI-compatible) | "Contemplative" prediction notebook. |
| `Llama 3/1.0` | `unsloth/llama-3-8b(-Instruct)-bnb-4bit` | Stock unsloth Alpaca SFT tutorial + zero-shot prediction. |
| `Llama 3/3.1` | `meta-llama/meta-Llama-3.1-8B-Instruct` | Zero-shot, SFT train/predict, original-prompt prediction. |
| `Llama 3/3.2` | `unsloth/Llama-3.2-3B-Instruct` | `original/`, `cot/` and `reflection/` variants, each with train + predict notebooks. |
| `Mistral/base` | `unsloth/mistral-7b-bnb-4bit` (non-instruct) | Zero-shot, SFT train, SFT predict. |
| `Mistral/0.2` | `unsloth/mistral-7b-instruct-v0.2-bnb-4bit` | Zero-shot, SFT train/predict (incl. batch), original-prompt prediction, HuggingFace zero-shot. |
| `Mistral/0.3` | `unsloth/mistral-7b-instruct-v0.3-bnb-4bit` | Zero-shot, SFT train/predict; `cot/` and `reflection/` variants. |
| `OpenAI` | `gpt-4o-2024-08-06` (API) | Zero-shot prediction. |
| `Phi 4` | `unsloth/Phi-4` | Zero-shot (unsloth and llama.cpp server variants), SFT train/predict; also contains the `Qwen_2.5_7b_cot` notebook. |
| `Qwen 2.5/7b-instruct` | `unsloth/Qwen2.5-7B-instruct` | Zero-shot (chat template and v2), SFT train/predict, CoT. |
| `Qwen 3` | Qwen3-14B through a local llama.cpp server ("Thinking ON") | Prediction notebook. |
| `Zephyr` | `unsloth/zephyr-sft-bnb-4bit` | Stock unsloth DPO tutorial example + zero-shot prediction. |
| `Utils` | – | `Parse Tests.ipynb`, prediction-parsing helper. |

## External prerequisites

The notebooks reference paths that live outside this repo (documented here,
not committed):

- `tokens.json` (HF / OpenAI / Gemini API keys) is expected at `~/tokens.json`
  (two levels above the repo root; all notebooks open it via
  `folder_path+'../../tokens.json'`).
- Trained LoRA adapters: `Trained Models/SemEval 2017/` (absolute path on the
  machine, e.g. `/home/penhfel/github/Trained Models/SemEval 2017/`) and the
  relative `Tests/outputs/` directory.
- `Reasoning Generator/reasoning_training-phi-4.json` – required by the two
  CoT SFT training notebooks; generated by an external reasoning-generation
  step (the SemEval 2019 analogue is `Models/SemEval 2019/Create reasoning.ipynb`).
