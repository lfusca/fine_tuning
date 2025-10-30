# train.py — Fine-tuning CAUSAL LM com LoRA (compatível com versões antigas do transformers)
import os, json, torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    Trainer, TrainingArguments, DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model

# =================== CONFIG ===================
DEFAULT_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # aberto, sem login
MODEL_PATH = os.getenv("MODEL_PATH", "").strip()          # caminho local 100% offline (opcional)

DATA_DIR = "data"
OUT_DIR = "ft-local-out"

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # silencia aviso no Windows

# =================== HELPERS ===================
def format_example(ex):
    instruction = str(ex["instruction"]).strip()
    inp = str(ex.get("input") or "").strip()
    out = str(ex["output"]).strip()
    if inp:
        return f"### Instrução:\n{instruction}\n\n### Entrada:\n{inp}\n\n### Resposta:\n{out}"
    return f"### Instrução:\n{instruction}\n\n### Resposta:\n{out}"

def read_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def get_model_id():
    if MODEL_PATH and os.path.isdir(MODEL_PATH):
        return MODEL_PATH, True
    return DEFAULT_MODEL_ID, False

# =================== MAIN ===================
def main():
    train_path = os.path.join(DATA_DIR, "train.jsonl")
    val_path   = os.path.join(DATA_DIR, "val.jsonl")

    train_list = read_jsonl(train_path)
    val_list   = read_jsonl(val_path)

    if not train_list:
        raise RuntimeError("data/train.jsonl está vazio ou ausente.")

    # Split robusto: garante que sempre haja pelo menos 1 em train
    if not val_list:
        if len(train_list) == 1:
            val_list = [train_list[0]]
        else:
            cut = max(1, int(len(train_list) * 0.1))
            val_list = train_list[:cut]
            train_list = train_list[cut:]
            if len(train_list) == 0:
                train_list, val_list = val_list, [val_list[0]]

    ds_train = Dataset.from_list(train_list).map(lambda x: {"text": format_example(x)})
    ds_val   = Dataset.from_list(val_list).map(lambda x: {"text": format_example(x)})

    model_id, local_only = get_model_id()
    print(f"Carregando modelo: {model_id} | local_files_only={local_only}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, local_files_only=local_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_gpu = torch.cuda.is_available()
    dtype = torch.float16 if use_gpu else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,                 # compatível; em versões antigas, também aceitaria torch_dtype
        local_files_only=local_only  # se apontar MODEL_PATH, nada será baixado
    )
    if use_gpu:
        model = model.to("cuda")

    # === LoRA (leve, sem bitsandbytes) ===
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj"]
    )
    model = get_peft_model(model, lora_cfg)

    # Tokenização
    MAX_LEN = 1024
    def tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LEN,
            padding=False
        )

    ds_train_tok = ds_train.map(tok, batched=True, remove_columns=ds_train.column_names)
    ds_val_tok   = ds_val.map(tok,   batched=True, remove_columns=ds_val.column_names)

    # Collator causal LM (labels = input_ids)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # === TrainingArguments minimalistas (sem evaluation_strategy) ===
    args = TrainingArguments(
        output_dir=OUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=1 if not use_gpu else 2,
        gradient_accumulation_steps=8 if not use_gpu else 4,
        learning_rate=2e-4,
        logging_steps=10,
        save_steps=200,
        fp16=use_gpu,
        bf16=False,
        report_to=[],                # sem wandb
        remove_unused_columns=False  # importante p/ causal LM
    )

    print(f"Train size: {len(ds_train_tok)} | Val size: {len(ds_val_tok)}")

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train_tok,
        eval_dataset=ds_val_tok,     # podemos avaliar manualmente depois
        data_collator=collator,
        tokenizer=tokenizer
    )

    trainer.train()

    # Avaliação manual (opcional); funciona mesmo sem evaluation_strategy
    try:
        metrics = trainer.evaluate()
        print("Métricas de validação:", metrics)
    except Exception as e:
        print("Avaliação pulada:", e)

    out_dir = os.path.join(OUT_DIR, "checkpoint")
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"✅ Checkpoint salvo em: {out_dir}")

if __name__ == "__main__":
    main()
