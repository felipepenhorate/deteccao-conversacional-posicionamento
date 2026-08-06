# Models/SemEval 2019 (RumourEval 2019)

Experiments that run stance-classification predictions on the SemEval-2019 data
prepared in [`Datasets/SemEval 2019`](../../Datasets/SemEval%202019).

## Task

Rumour stance classification (SemEval-2019 Task 8): given a conversation thread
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
Generate_Datasets/rumour-eval-2019/generate_datasets.py
        │  (raw RumourEval 2019 corpus → 30 JSON variants)
        ▼
Datasets/SemEval 2019/                      ← dataset files
        │
        ▼
Models/SemEval 2019/<Model>/<Variant>/      ← this folder (train + predict notebooks)
        │  (zero-shot and/or after LoRA SFT / GRPO)
        ▼
Predictions/SemEval 2019/*.json             ← raw model predictions
        │
        ▼
Models/SemEval 2019/Compare Results - 2019*.ipynb  →  Resultados.xlsx / Kappa.xlsx
```

Typical notebook flow:

1. **Train** (`*_train_SFT*.ipynb`): load `Datasets/SemEval 2019/to_train_prompts_2019*.json`,
   format as instruction data, fine-tune with **unsloth LoRA SFT** (2 epochs for
   the "New Prompt" variants), save the adapter to `Trained Models/SemEval 2019/`
   (outside this repo).
2. **Predict** (`*_pred*.ipynb`): load the matching
   `Datasets/SemEval 2019/prompt_eval_2019*.json`, generate a label per prompt
   (zero-shot, or with the trained LoRA adapter), parse the answer word
   (`support` / `deny` / `query` / `comment`), and write
   `Predictions/SemEval 2019/<name>.json`.

## Dataset files used

Each dataset variant exists as a pair: `to_train_prompts_2019*` (training,
6,702 items) and `prompt_eval_2019*` (test, 1,827 items). Every item is
`{"prompt": ..., "label": ...}`. Twitter-only variants have 5,568 / 1,066 items.

| Suffix | Meaning |
| --- | --- |
| *(no suffix)* | "Old" prompt template, full scope (Twitter + Reddit), random names, per-reply stance lines included. |
| `_new_prompt` | "New" prompt template: `First Message` + `Conversation` + `Current Message`, with per-reply stance lines. |
| `_new_prompt_complete` | New prompt with the **complete** thread (predecessors + target + successors). |
| `_new_prompt_complete_w_o_label` | Same but **without** the per-reply stance lines. |
| `_new_prompt_without_labels` | New prompt without per-reply stance lines (ancestors only). |
| `_new_prompt_only_question` | New prompt variant showing **only** the current message (no first message, no conversation). |
| `_new_prompt_w_o_labels_only_first` | New prompt with **only** First Message + Current Message, no labels. |
| `_only_twitter*` | Twitter-only scope (no Reddit threads). |
| `_only_twitter_fixed` / `_fixed_names` | Twitter-only or full scope with speaker names assigned deterministically ("fixed"). |
| `supervised_*_data[`_complete`]` | Raw conversations (`conversation` list + `label`, `message_index` for complete) for encoder models (ModernBERT, DSPy). |

`requirements.txt` is a `pip freeze` snapshot of the environment used to run
these notebooks (torch 2.5.1+cu121, transformers 4.48.3, unsloth, vllm, trl,
peft, flash-attn, openai, xlsxwriter, etc.). Most local notebooks also expect a
`tokens.json` file (HF/OpenAI/Gemini API keys) next to the repo root.

## Folder structure

### Top-level analysis notebooks

| File | Purpose |
| --- | --- |
| `Compare Results - 2019.ipynb` | Loads all `Predictions/SemEval 2019/*.json`, computes per-model classification report (macro-F1 ranking) and a Cohen's Kappa matrix between models. |
| `Compare Results - 2019 (Only New Prompt).ipynb` | Same, filtered to `new_prompt` prediction files. |
| `Compare Results - 2019 (Only Qwen 3).ipynb` | Same, filtered to Qwen-3 predictions; writes `Qwen 3 Results.xlsx`. |
| `Compare Results - 2019 (WIthout First Message).ipynb` | Same comparison excluding the 81 examples where the target is the first message. |
| `Compare Results - 2019 Generate Excel.ipynb` | Same metrics, exported to `Resultados.xlsx` (per-class precision/recall/F1, accuracy, macro-F1 per model). |
| `Compare only different prompt.ipynb` | Focused comparison of the Mistral 0.3 New Prompt / WOLF / WO-Labels variants (kappa, confusion matrices). |
| `Evaluation - Dataset.ipynb` | Label distribution of first-message (empty-conversation) examples in train/test. |
| `Analyse Example.ipynb` | Qualitative error analysis of the `support` class using a local LLM. |
| `Example per Class.ipynb` | Conversation-size distribution per class for train and test. |
| `Compute Number Tokens Prediction.ipynb` | Token-count statistics of the `prompt_eval_2019.json` prompts (tiktoken). |
| `Create reasoning.ipynb` | Generates synthetic "thinking" traces for `to_train_prompts_2019_thinking.json` using a local model. |
| `Kappa.xlsx` / `Resultados.xlsx` / `Qwen 3 Results.xlsx` | Committed metric spreadsheets (see comparison notebooks). |

### Notebook name conventions

- `*_train_SFT*.ipynb` – LoRA SFT training on `to_train_prompts_2019*.json`.
- `*_pred*.ipynb` – prediction on `prompt_eval_2019*.json` (zero-shot unless SFT is in the name).
- `*_pred_SFT*.ipynb` – prediction **with** the trained adapter.
- `*_0_pred.ipynb` – zero-shot prediction (Qwen 3 folder).
- `[WO Labels]` – trains/predicts on `*_new_prompt_without_labels.json`.
- `[WOLF]` – trains/predicts on `*_new_prompt_w_o_labels_only_first.json`
  ("Without Labels, Only First message").
- `[OQ]` – trains/predicts on `*_new_prompt_only_question.json` ("Only Question").
- `[CO]` – trains/predicts on `*_new_prompt_complete.json` ("COmplete conversation").
- `[COWL]` – trains/predicts on `*_new_prompt_complete_w_o_label.json`
  ("COmplete WithOut Labels").

### Model subfolders

| Folder | Base model | What it contains |
| --- | --- | --- |
| `Gemma 3/4B` | `unsloth/gemma-3-4b-it` | SFT train + SFT prediction on the old prompt; one stock unsloth tutorial notebook. |
| `Gemini` | `gemini-2.0-flash` (API) | Zero-shot prediction only (OpenAI-compatible Google endpoint). |
| `Deepseek/Llama 8b` | `unsloth/DeepSeek-R1-Distill-Llama-8B` | Zero-shot prediction (old prompt); a vLLM variant using Phi-4-style prompts. |
| `Qwen 2.5/3B` | `unsloth/Qwen2.5-3B-Instruct` | SFT train/predict on old prompt; `New Prompt/` subfolder adds the new-prompt variants ([WO Labels], [WOLF]). |
| `Qwen 2.5/14B` | `unsloth/Qwen2.5-14B-Instruct` | SFT train + predict on old prompt (vLLM fast inference). |
| `Qwen 3/4B (New Prompt)` | `unsloth/Qwen3-4B-Instruct-2507` | Full matrix of new-prompt variants: base, [CO], [COWL], [OQ], [WO Labels], [WOLF] – each with 2-epoch SFT training, SFT prediction, and zero-shot prediction. |
| `Llama 3/3.1` | `meta-llama/meta-Llama-3.1-8B-Instruct` | Old-prompt SFT + fixed-names variants + `New Prompt/` variants ([WO Labels], [WOLF]). |
| `Llama 3/3.2` | `unsloth/Llama-3.2-3B-Instruct` | Same layout as 3.1 (old prompt + New Prompt variants). |
| `Mistral/base` | `unsloth/mistral-7b` (non-instruct) | Zero-shot, SFT train, SFT predict on old prompt. |
| `Mistral/0.2` | `unsloth/mistral-7b-instruct-v0.2` | Zero-shot + SFT on old prompt. |
| `Mistral/0.3/Normal` | `unsloth/mistral-7b-instruct-v0.3` | Zero-shot + SFT (1 and 2 epochs) on old prompt. |
| `Mistral/0.3/New Prompt` | same | New-prompt variants: base, [OQ], [WO Labels], [WOLF] (2-epoch SFT + predictions). |
| `Mistral/0.3/Prompt Phi-4` | same | Trains/predicts with Phi-4-generated prompts (`training_data_info_2019.json` / `test_data_info_2019.json`). |
| `Mistral/0.3/Fixed_Names` | same | SFT + prediction on fixed-name prompts (`*_fixed_names.json` – see validation notes). |
| `Mistral/0.3/Expanded` | same | SFT on expanded training sets (`to_train_prompts_2019_expanded*.json` – see validation notes), predicts on `prompt_eval_2019.json`. |
| `Mistral/0.3/GRPO` | same | GRPO training (unsloth `PatchFastRL` + `GRPOTrainer`, vLLM) + vLLM prediction with the GRPO LoRA. |
| `GPT-OSS` | `unsloth/gpt-oss-20b` | Zero-shot and fine-tuned prediction through a llama.cpp server; SFT with the OpenAI/Harmony format; GGUF conversion helper. |
| `OpenAI` | `gpt-4o-2024-08-06` (API) | Zero-shot prediction; `Batch/` builds the batch-request JSONL, submits it to the OpenAI Batch API, and maps results back. |
| `Phi 14B` | `unsloth/Phi-4` | Old-prompt zero-shot + SFT train/predict; `Create Prompt/` generates expanded Phi-4 prompts (`Phi_14B_Create_Prompt*`) and synthetic data; `New Prompt/` has the new-prompt variants ([WO Labels], [WOLF]). |
| `Dspy` | any local llama.cpp/ollama model | DSPy `Classify` signature with MIPROv2 prompt optimization; SFT of Phi-4 on the DSPy-optimized instructions. |
| `ModernBert` | `answerdotai/ModernBERT-base` / `-large` | Encoder fine-tuning (HF `Trainer`) on `supervised_*_data.json`: Standard (first+last message), Temporal (all previous messages), expanded/GPT-expanded variants. |
| `ModernBert/Context Usage` | `answerdotai/ModernBERT-base` | Context ablations on `supervised_*_data_complete.json`: `Complete` (before/after context), `Only First`, `With Context`, `Without context` – each with a `(predict)` twin. |
| `ModernBert/Test New Architecture` | ModernBERT backbone | Prototype architectures: per-message pooling + rotary embeddings + flash attention over message positions (`Batch_Model`), and standalone rotary-embedding tests. |

## Validation notes (checked against `Datasets/SemEval 2019`)

The dataset inputs are consistent with the generator:
- All `*_train_SFT*` notebooks read `to_train_prompts_2019*.json` and all
  `*_pred*` notebooks read the matching `prompt_eval_2019*.json`, and every
  referenced file **exists** in `Datasets/SemEval 2019` for the new-prompt /
  old-prompt / twitter / without-labels / only-question / complete variants.
- `Predictions/SemEval 2019/` contains the corresponding prediction outputs
  (labels embedded per key match the gold `supervised_test_data.json` labels).

Known issues found during validation (notebooks that will fail as-is):

1. **Fixed-names files renamed**: `prompt_eval_2019_random_names.json` /
   `to_train_prompts_2019_random_names.json` were generated with
   `name_mode='fixed'` (deterministic names) and have been renamed to
   `prompt_eval_2019_fixed_names.json` / `to_train_prompts_2019_fixed_names.json`,
   matching what `Llama 3/3.1/*fixed_names*.ipynb` and
   `Mistral/0.3/Fixed_Names/*.ipynb` load. The generator script and the
   `Generate_Datasets` README were updated accordingly.
2. **`Tests/` paths are broken**: `Compare Results - 2019 (WIthout First
   Message).ipynb`, `Evaluation - Dataset.ipynb`, `Mistral/0.3/Prompt Phi-4/*`
   and `Deepseek/Llama 8b/Deepseek_llama_8b_phi-4_vllm.ipynb` read
   `Tests/SemEval 2019/Phi 14B/{test,train}ing_data_info_2019.json`, but the
   files live in `Models/SemEval 2019/Phi 14B/` (a `Tests/` folder does not
   exist). The DSPy notebooks similarly point to
   `Tests/SemEval 2019/ModernBert/supervised_*.json` instead of the `ModernBert/`
   folder copies.
3. **External training data**: `Mistral/0.3/Expanded/*` expect
   `to_train_prompts_2019_expanded.json` / `_expanded_v2.json` and
   `ModernBert` expects `supervised_training_data_expanded.json` /
   `synthetic_training_data.json` – none are committed in `Datasets/`.
4. **External paths / secrets**: GRPO training reads the dataset from the
   sibling repo `training-conversational-stance`; all local runs expect a
   `tokens.json` file with API keys and save adapters to
   `Trained Models/SemEval 2019/` (outside this repo).
5. **Cosmetic**: filename typo `(WIthout First Message)`; `Resultados.xlsx` is
   stale (49 model rows vs. the 77 prediction files now on disk); in
   `Analyse Example.ipynb`, `wrong_examples_keys` also collects correct
   `support` examples (used consistently afterwards).
