# llm-post-training-minimal

小型LLMに対して、SFT と DPO を最小構成で試すための学習用リポジトリです。

目的は「本格的な精度」ではなく、Post-training の基本的な流れを手元で動かして理解することです。

## 含まれるもの

- SFT: Supervised Fine-Tuning
- DPO: Direct Preference Optimization
- LoRA: PEFT による軽量ファインチューニング
- 推論スクリプト
- 最小サンプルデータ

## 非目的

以下はこの最小版では扱いません。

- PPO / RLHF
- GRPO
- Reward Model の学習
- 分散学習
- 本格的な評価ベンチマーク

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Windows PowerShell の場合:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

## 1. SFT を実行

```bash
python scripts/train_sft.py --config configs/sft.yaml
```

出力先:

```text
outputs/sft-qwen-mini
```

## 2. SFT済みモデルで推論

```bash
python scripts/infer.py \
  --adapter outputs/sft-qwen-mini \
  --prompt "LoRAを一言で説明してください。"
```

## 3. DPO を実行

```bash
python scripts/train_dpo.py --config configs/dpo.yaml
```

出力先:

```text
outputs/dpo-qwen-mini
```

## 4. DPO済みモデルで推論

```bash
python scripts/infer.py \
  --adapter outputs/dpo-qwen-mini \
  --prompt "SFTとDPOの違いを説明してください。"
```

## データ形式

### SFT

`data/sft_sample.jsonl`

```json
{"instruction":"質問や指示","response":"望ましい回答"}
```

### DPO

`data/dpo_sample.jsonl`

```json
{"prompt":"質問や指示","chosen":"好ましい回答","rejected":"好ましくない回答"}
```

## モデル変更

`configs/sft.yaml` と `configs/dpo.yaml` の `model_name` を変更してください。

軽量候補:

- `Qwen/Qwen2.5-0.5B-Instruct`
- `HuggingFaceTB/SmolLM2-360M-Instruct`

GPUメモリが少ない場合は `use_4bit: true` を試してください。

## 注意

このサンプルデータは非常に小さいため、品質向上は期待しないでください。学習パイプラインの理解用です。
