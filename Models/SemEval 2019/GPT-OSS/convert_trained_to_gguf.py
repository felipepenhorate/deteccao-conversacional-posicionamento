from unsloth import FastLanguageModel

# 1. Load your trained LoRA model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/home/penhfel/github/Trained Models/SemEval 2019/gpt_oss_sft",
    max_seq_length=2048,  # Match your training settings
    load_in_4bit=True,
)

# 2. Export directly to Q4_0 GGUF
model.save_pretrained_gguf(
    "/home/penhfel/Models/Fine_Tuned_GPT_OSS",
    tokenizer,
    quantization_method="q4_0"
)
