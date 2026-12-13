"""QLoRA training. Saves one adapter per epoch; pick the epoch by dev F1, never by loss."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

from slotfill.data import read_jsonl, target
from slotfill.run import messages

MODEL, REVISION = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"


def encode(tok, row, max_len):
    """Token ids with the prompt masked, so only the JSON answer is learned. None if too long."""
    prompt = tok.apply_chat_template(messages(row["text"], "short"), tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    answer = json.dumps(target(row), ensure_ascii=False) + "<|im_end|>"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(answer, add_special_tokens=False)["input_ids"]
    if len(p) + len(t) > max_len:
        return None
    return {"input_ids": p + t, "labels": [-100] * len(p) + t}


def collate(pad_id):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)

        def pad(k, v):
            return torch.tensor([b[k] + [v] * (n - len(b[k])) for b in batch])
        ids = pad("input_ids", pad_id)
        mask = torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])
        return {"input_ids": ids, "labels": pad("labels", -100), "attention_mask": mask}
    return fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    rows = read_jsonl(a.data)
    data = [e for e in (encode(tok, r, a.max_len) for r in rows) if e]
    log = {**vars(a), "model": MODEL, "revision": REVISION, "used": len(data), "skipped_too_long": len(rows) - len(data),
           "data_sha256": hashlib.sha256(Path(a.data).read_bytes()).hexdigest()}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "run.json").write_text(json.dumps(log, indent=1))
    print(log)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    Trainer(model=model, train_dataset=data, data_collator=collate(tok.pad_token_id), args=TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=2,
        gradient_accumulation_steps=4, warmup_steps=20, lr_scheduler_type="cosine", fp16=True,
        logging_steps=10, save_strategy="epoch", seed=a.seed, report_to="none",
        remove_unused_columns=False)).train(resume_from_checkpoint=a.resume or None)


if __name__ == "__main__":
    main()
