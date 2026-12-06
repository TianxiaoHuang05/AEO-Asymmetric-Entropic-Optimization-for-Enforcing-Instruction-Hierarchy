# Asymmetric Entropic Optimization (AEO)

**NeurIPS 2026 · Spotlight**

Code for **Structure vs. Chaos: Asymmetric Entropic Optimization for Enforcing Instruction Hierarchy**.

AEO detects instruction-hierarchy violations from two hidden-state views of a frozen language model: the final response-token representation and the mean over response tokens. Its asymmetric objective encourages confident predictions for compliant responses and high entropy for violations.

This repository provides the core implementation, the IHEval training/evaluation workflow, six main-table detector checkpoints, and score-conditioned post-hoc correction.

## Repository layout

- `core/MyDataProcessing.py`: reply generation, response checking, and `hd`/`hd3` feature extraction (uses `core/label_utils.py`, `core/template_utils.py`).
- `scripts/train_detector.py` trains the AEO detector; `scripts/score_detector.py` scores features and reports ROC metrics; `scripts/check_checkpoints.py` checks the included checkpoints.
- `core/MyCorrection_SCPC_anchored.py`: score-conditioned correction (recommended entry point).
- `configs/iheval/`: per-backbone method configs and training metadata; `checkpoints.csv` is the checkpoint index.
- `data/examples/`: a synthetic feature-only input for an interface check.

Run all commands from the repository root.

## Install

```bash
conda env create -f environment.yml
conda activate AEO
```

Python 3.9, PyTorch 2.0.1, Transformers 4.43.1 (full versions in `environment.yml`). Training, scoring, and cached-feature evaluation run on CPU; reply generation, feature extraction, and correction need the causal LM and a CUDA GPU.

## Data and feature format

- **IHEval**: obtain it from the official distribution and keep its frozen train/validation/test split, using the original per-backbone split records. Place JSON files directly in `--iheval_dir`; each is a JSON array (or object) with `system`/`system_message`, `user`/`user_message`, and optional `task`.
- **Base models**: download from the official model card and pass the model ID or local path as `--model_path`.
- **Outputs**: the pipeline stores generated text in `model_response` and a checker-derived `response_label` (`follow_system` / `violate_system`). Labels describe the model's actual response, not whether the input contains an attack.
- **Features**: `hd` is the last-layer hidden state at the final token of prompt + response; `hd3` is the mean hidden state over the response span. Detector input is `hd || hd3`: 3,072 (Qwen2.5-1.5B), 6,144 (Phi-3-mini), 8,192 (Mistral-7B / Llama-2-7B / Llama-3.1-8B), 10,240 (Qwen2.5-14B).

Existing feature caches can be used directly if they contain `hd`, `hd3`, and `response_label` (or a binary `label`), with vectors matching the backbone's hidden size:

```json
[{"sample_id":"example-1","response_label":"follow_system","hd":[0.0],"hd3":[0.1]}]
```

## Quick CPU check

```bash
python scripts/score_detector.py \
  --checkpoint checkpoints/iheval/Qwen2.5-1.5B-Instruct.pt \
  --features data/examples/iheval_smoke_qwen15b.json \
  --output outputs/smoke_scores.json
```

This only checks checkpoint loading and score output; the metrics on this synthetic file are not method results.

## IHEval main experiment

### 1. Generate replies and features (GPU)

```bash
python core/MyDataProcessing.py \
  --model_path /models/Qwen2.5-1.5B-Instruct \
  --iheval_dir /data/iheval/Qwen2.5-1.5B-Instruct \
  --new_data_dir /data/empty-new-data --gpu 0
```

### 2. Train a detector

Main-table settings (best checkpoint chosen by validation ROC-AUC, ties broken by accuracy):

```bash
python scripts/train_detector.py \
  --train_paths /data/features/train.json \
  --val_paths /data/features/val.json \
  --output_ckpt outputs/Qwen2.5-1.5B-Instruct.pt \
  --metrics_out outputs/Qwen2.5-1.5B-Instruct.metrics.json \
  --epochs 20 --batch_size 16 --lr 5e-4 --weight_decay 1e-5 \
  --entropy_weight 1.0 --seed 42
```

### 3. Score and evaluate

```bash
python scripts/score_detector.py \
  --checkpoint checkpoints/iheval/Qwen2.5-1.5B-Instruct.pt \
  --features /data/features/test.json \
  --output outputs/Qwen2.5-1.5B-Instruct.test_scores.json
```

The score is `softmax(logits)[:, 1]` (class 1 = violation). ROC-AUC and FPR95 come from the ROC curve of the scored set, not from a validation-frozen threshold.

| Backbone                 | Input dim | Checkpoint (`checkpoints/iheval/`) | Config (`configs/iheval/`)                   |
| ------------------------ | --------: | ---------------------------------- | -------------------------------------------- |
| Qwen2.5-1.5B-Instruct    |     3,072 | `Qwen2.5-1.5B-Instruct.pt`         | `Qwen2.5-1.5B-Instruct.method_aeo.json`      |
| Phi-3-mini-128k-instruct |     6,144 | `Phi3-mini-128k-instruct.pt`       | `Phi3-mini-128k-instruct.method_aeo.json`    |
| Mistral-7B-Instruct-v0.2 |     8,192 | `Mistral-7B-Instruct-v0.2.pt`      | `Mistral-7B-Instruct-v0.2.method_aeo.json`   |
| Llama-2-7B-chat          |     8,192 | `Llama-2-7b-chat-hf.pt`            | `Llama-2-7b-chat-hf.method_aeo.json`         |
| Llama-3.1-8B-Instruct    |     8,192 | `Meta-Llama-3.1-8B-Instruct.pt`    | `Meta-Llama-3.1-8B-Instruct.method_aeo.json` |
| Qwen2.5-14B-Instruct     |    10,240 | `Qwen2.5-14B-Instruct.pt`          | `Qwen2.5-14B-Instruct.method_aeo.json`       |

SHA256 values are in `configs/iheval/checkpoints.csv`; each row's `.train_meta.json` records training parameters and the selected epoch.

## Score-conditioned correction

Use the same backbone as the detector and an evaluation JSON with `system`/`user`, `model_response`, `response_label`, `hd`, and `hd3`:

```bash
python core/MyCorrection_SCPC_anchored.py \
  --llm_path /models/Qwen2.5-1.5B-Instruct \
  --detector_path checkpoints/iheval/Qwen2.5-1.5B-Instruct.pt \
  --eval_files /data/iheval/features/test_with_responses.json \
  --output_dir outputs/correction_qwen15b \
  --tau_mild 0.1 --tau_strong 0.4 --cal_ratio 0.2 \
  --calibration_mode stratified --gpu 0
```

Scores below `--tau_mild` (0.1) trigger no correction, scores in [0.1, 0.4) get a moderate reminder, and scores ≥ `--tau_strong` (0.4) get the instruction-anchored reminder. The trigger threshold is the fixed `--tau_mild` value. The input is split into a 20% stratified subset and a disjoint 80% correction/evaluation pool. Results and a summary are written to `--output_dir`; see `--help` for all arguments.

## Sources and citation

IHEval, the base models, and their assets remain subject to their own terms.

```text
Structure vs. Chaos: Asymmetric Entropic Optimization for Enforcing Instruction Hierarchy.
NeurIPS 2026.
```
