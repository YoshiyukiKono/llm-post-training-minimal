import argparse
import os
import yaml
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel
from trl import DPOTrainer, DPOConfig


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dpo.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    tokenizer_source = cfg["sft_adapter_dir"] if os.path.exists(cfg["sft_adapter_dir"]) else cfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = None
    if cfg.get("use_4bit", False):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            bnb_4bit_quant_type="nf4",
        )

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        trust_remote_code=True,
        device_map="auto" if torch.cuda.is_available() else None,
        quantization_config=quantization_config,
    )

    if os.path.exists(cfg["sft_adapter_dir"]):
        model = PeftModel.from_pretrained(base_model, cfg["sft_adapter_dir"])
        model = model.merge_and_unload()
        print(f"Loaded and merged SFT adapter: {cfg['sft_adapter_dir']}")
    else:
        model = base_model
        print("SFT adapter not found. Running DPO from base model.")

    dataset = load_dataset("json", data_files=cfg["train_file"], split="train")

    peft_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    train_args = DPOConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        max_length=cfg["max_seq_length"],
        max_prompt_length=cfg["max_prompt_length"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        report_to="none",
        beta=cfg["beta"],
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=train_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"DPO adapter saved to: {cfg['output_dir']}")


if __name__ == "__main__":
    main()
