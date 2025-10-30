# infer.py — usa o modelo base + adaptador LoRA gerado no treino (sem login)
import os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# Se você baixou o modelo para uma pasta local, defina MODEL_PATH
BASE = os.getenv("MODEL_PATH", "").strip() or "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LOCAL_ONLY = bool(os.getenv("MODEL_PATH", "").strip())  # True se apontou para pasta local
ADAPTER = "ft-local-out/checkpoint"  # pasta salva pelo train.py

def build_prompt(instruction, entrada):
    return f"""### Instrução:
{instruction}

### Entrada:
{entrada}

### Resposta:
"""

instruction = "Gere um orçamento em JSON válido para serviço automotivo. Siga o schema. Responda APENAS o JSON. Não gere outras informações. Mantenha-se apenas com os dados enviados na entrada"
entrada = """Cliente: Lucas Gomes
Serviço: Revisão básica + troca de velas (4)
Veículo: Fiesta 1.6 2012
Observações: usar vela NGK
Descontos: 5% em total
"""

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(BASE, use_fast=True, local_files_only=LOCAL_ONLY)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Modelo base
dtype = torch.float16 if torch.cuda.is_available() else torch.float32
base_model = AutoModelForCausalLM.from_pretrained(
    BASE,
    dtype=dtype,                     # <- use dtype (evita aviso)
    local_files_only=LOCAL_ONLY
)
if torch.cuda.is_available():
    base_model = base_model.to("cuda")

# Carrega adaptador LoRA
model = PeftModel.from_pretrained(base_model, ADAPTER)
model.eval()

# Prompt -> ids
prompt = build_prompt(instruction, entrada)
inputs = tokenizer(prompt, return_tensors="pt")
if torch.cuda.is_available():
    inputs = {k: v.to("cuda") for k, v in inputs.items()}

# Geração
with torch.no_grad():
    out_ids = model.generate(
        **inputs,
        max_new_tokens=300,
        temperature=0.2,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

print(tokenizer.decode(out_ids[0], skip_special_tokens=True))
