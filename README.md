# CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information

Official implementation of **CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information**.

[**ALFWorld Model (HF)**](https://huggingface.co/zongqing0068/CoWISE-ALFWorld-Qwen2.5-7B) · [**WebShop Model (HF)**](https://huggingface.co/zongqing0068/CoWISE-WebShop-Qwen3.5-9B) · [**Cold-Start SFT Dataset (HF)**](https://huggingface.co/datasets/zongqing0068/CoWISE-SFT) · [**License (Apache 2.0)**](LICENSE)

<p align="center">
  <img src="assets/overview.png" width="96%" alt="CoWISE Training Overview">
</p>

## Overview

Most world models for LLM agents are trained to reproduce exact next-state observations, spending capacity on irrelevant details that do not necessarily improve decisions. **CoWISE** instead lets the agent's task outcome determine both *what* world information the world model expresses and *in what form*, while training both roles on **one shared LLM backbone**:

1. **Stage 1 — Cold-Start SFT (`sft/`)**: Initializes the shared backbone so the agent can propose actions and make `KEEP` / `REVISE` review decisions, and the world model can express predicted outcomes across diverse text formats and sandboxed Python programs.
2. **Stage 2 — Joint Reinforcement Learning (`joint_rl/`)**: At each step, the agent proposes an action, the world model predicts its outcome, and the agent keeps or revises the action before executing in the real environment. Both roles are jointly optimized from task outcomes via Joint GRPO.
3. **Inference & Evaluation (`evaluation/`)**: Supports both **Joint Rollout** (agent + world model with up to $K = 3$ review/revision rounds per step by default, overridable via `--max-revisions`) and **Agent-Only** inference (standalone agent execution with zero world-model calls at test time).

---

## Released Models & Datasets

### Checkpoints

| Benchmark | Hugging Face Checkpoint | Base Backbone | Size | Eval Success (Joint R3) |
| --- | --- | --- | ---: | ---: |
| **ALFWorld** | [`zongqing0068/CoWISE-ALFWorld-Qwen2.5-7B`](https://huggingface.co/zongqing0068/CoWISE-ALFWorld-Qwen2.5-7B) | `Qwen/Qwen2.5-7B-Instruct` | 15.24 GB | **93.07%** |
| **WebShop** | [`zongqing0068/CoWISE-WebShop-Qwen3.5-9B`](https://huggingface.co/zongqing0068/CoWISE-WebShop-Qwen3.5-9B) | `Qwen/Qwen3.5-9B` | 18.84 GB | **88.28%** |

### Cold-Start SFT Dataset

[`zongqing0068/CoWISE-SFT`](https://huggingface.co/datasets/zongqing0068/CoWISE-SFT) provides the cold-start SFT training data (`15,000` examples per setting: `3,000` expert actions, `3,000` `KEEP`/`REVISE` review decisions, and `9,000` world-model targets; **82.28 MB** total) across all **4 benchmarks** (`alfworld`, `webshop`, `scienceworld`, `hotpotqa`) and **2 backbones** (`Qwen2.5-7B-Instruct` and `Qwen3.5-9B`).

---

## 1. Installation

Model serving and training require **Linux (`x86_64`)** and **Python 3.12** (evaluation runs on a single `24 GB+` GPU; default full-parameter SFT and Joint RL configurations use `4 × 80 GB` GPUs).

```bash
conda create -n cowise python=3.12 -y
conda activate cowise

# Option A: Install core serving + benchmark dependencies for evaluation only
bash install.sh --benchmark alfworld
# (Use --benchmark webshop, scienceworld, hotpotqa, or all as needed)

# Option B: Install all 4 benchmarks + SFT & Joint RL training dependencies (VERL + FlashAttention)
bash install.sh --benchmark all --training
```

When run inside Conda, `install.sh` automatically installs OpenJDK 11 (required by WebShop and ScienceWorld) and `libseccomp` (required to isolate world-model Python execution) if not already present on the host.

---

## 2. Quick Start: Evaluate Released CoWISE Checkpoints

This section walks through evaluating our two released checkpoints (`CoWISE-ALFWorld-Qwen2.5-7B` and `CoWISE-WebShop-Qwen3.5-9B`), which `eval` loads automatically when `--model` is omitted (to evaluate `scienceworld`, `hotpotqa`, or your own checkpoints, pass `--model <path_or_hf_id>` as shown in [Section 3.4](#34-step-4-evaluate-your-trained-model)). All downloaded models and simulator files are cached under `.assets/` by default (override with `COWISE_ASSETS=/path/to/assets` or `--assets`).

### 2.1 Step 1: Download Released Checkpoints & Benchmark Data

```bash
# Download the released CoWISE model weights
bash run.sh download-model alfworld   # zongqing0068/CoWISE-ALFWorld-Qwen2.5-7B (15.24 GB)
bash run.sh download-model webshop    # zongqing0068/CoWISE-WebShop-Qwen3.5-9B  (18.84 GB)

# Download the corresponding benchmark environment assets
bash run.sh download-data benchmark alfworld   # ~143 MB download, ~2.2 GB extracted
bash run.sh download-data benchmark webshop    # ~10 MB download, ~100 MB with Lucene index
```

*(If you skip Step 2.1 on an internet-connected machine, `bash run.sh eval` will also download any missing checkpoint or benchmark files automatically on first run.)*

### 2.2 Step 2: Run Evaluation

`eval` launches a local vLLM server, evaluates the fixed test episodes in `benchmarks/<benchmark>/episodes.json`, and writes per-episode traces and `metrics.json` to `runs/<benchmark>/<backbone>/eval-<mode>-<timestamp>/`.

CoWISE supports two inference modes on the **same shared checkpoint** (configured in `benchmarks/<benchmark>/evaluation.json` and overridable on the CLI):
- **Joint Rollout (`--mode joint`, default)**: At each step, the agent proposes an action, the world model predicts its outcome, and the agent keeps or revises the action for up to `--max-revisions K` rounds before executing in the real environment.
- **Standalone Agent-Only (`--mode agent-only`)**: The agent executes its proposed action directly at every step with zero world-model calls at test time.

```bash
# 1. Joint Rollout evaluation (default: agent + world model)
bash run.sh eval alfworld --gpus 0
bash run.sh eval webshop --gpus 0

# Override the per-step revision budget K in joint mode (e.g., K=1, 2, or 3)
bash run.sh eval alfworld --mode joint --max-revisions 1 --gpus 0

# 2. Standalone Agent-Only evaluation (no world-model calls at test time)
bash run.sh eval alfworld --mode agent-only --gpus 0
bash run.sh eval webshop --mode agent-only --gpus 0
```

To reuse a single persistent vLLM server across multiple evaluation runs without reloading weights:

```bash
bash run.sh serve alfworld --gpus 0 --port 8000
bash run.sh eval alfworld --port 8000 --mode joint
bash run.sh eval alfworld --port 8000 --mode agent-only
```

Key evaluation hyperparameters & flags (`bash run.sh eval --help` for full list):

| Option | Description |
| --- | --- |
| `--mode {joint,agent-only}` | `joint` (default, agent + world-model rollout) or `agent-only` (standalone agent direct inference) |
| `--max-revisions K` | Max world-model review/revision rounds per step in `joint` mode (default: `3`) |
| `--model PATH_OR_HF_ID` | Evaluate a custom local checkpoint directory or Hugging Face model ID |
| `--gpus 0,1` | GPU device IDs used by the local vLLM server |
| `--tensor-parallel-size N` | Tensor parallelism degree for vLLM serving (default: `1`) |
| `--workers N` | Concurrent episode workers (default: `16`) |
| `--output DIR` | Custom output directory for traces and `metrics.json` |

---

## 3. Train and Evaluate Your Own CoWISE Model

CoWISE supports end-to-end training across all **4 benchmarks** (`alfworld`, `webshop`, `scienceworld`, `hotpotqa`) with either **`Qwen2.5-7B-Instruct`** (`Qwen/Qwen2.5-7B-Instruct`) or **`Qwen3.5-9B`** (`Qwen/Qwen3.5-9B`). Ensure training dependencies are installed first (`bash install.sh --benchmark <name> --training`).

### 3.1 Step 1: Prepare Benchmark Assets & Cold-Start SFT Data

Download the environment assets for your target benchmark and the cold-start SFT Parquet data:

```bash
# 1. Benchmark environment assets
bash run.sh download-data benchmark alfworld      # ~143 MB download
bash run.sh download-data benchmark webshop       # ~10 MB download
bash run.sh download-data benchmark scienceworld  # ~34 MB download

# For HotpotQA only: download local Wikipedia E5 index & corpus (~70 GB download, ~100 GB disk space),
# OR skip this and pass --retrieval-url http://<host>:<port>/retrieve to an existing Search-R1 server.
bash run.sh download-data retrieval hotpotqa

# 2. Cold-start SFT training data (specify one setting, or --all for all 8 splits / 82.28 MB)
bash run.sh download-data sft alfworld Qwen2.5-7B-Instruct
# bash run.sh download-data sft --all
```

### 3.2 Step 2: Stage 1 — Cold-Start SFT

`sft` downloads the official base model (`Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen3.5-9B`) if not already cached, runs full-parameter FSDP2 fine-tuning (`--epochs 3 --lr 1e-5 --batch-size 120` by default; pass `--wandb` to enable W&B logging), and exports a Hugging Face checkpoint under `runs/<benchmark>/<backbone>/sft/global_step_375/huggingface`:

```bash
bash run.sh sft alfworld Qwen2.5-7B-Instruct --gpus 0,1,2,3
```

### 3.3 Step 3: Stage 2 — Joint Reinforcement Learning

`joint-rl` automatically loads the Hugging Face checkpoint exported by Stage 1 (or a custom path via `--checkpoint`), runs Joint GRPO with real benchmark environments, and saves ready-to-evaluate Hugging Face checkpoints under `runs/<benchmark>/<backbone>/joint-rl/checkpoints/global_step_<step>/actor/huggingface` (final step `global_step_150`):

```bash
bash run.sh joint-rl alfworld Qwen2.5-7B-Instruct --gpus 0,1,2,3
```

Any other benchmark and backbone combination follows the exact same commands, for example:

```bash
bash run.sh sft webshop Qwen3.5-9B --gpus 0,1,2,3
bash run.sh joint-rl webshop Qwen3.5-9B --gpus 0,1,2,3
```

Key Joint RL hyperparameters & options (`bash run.sh joint-rl --help` for full list):

| Option | Default | Description |
| --- | ---: | --- |
| `--wm-advantage-weight` | `0.25` | World-model task-advantage scaling weight in `(0, 1]` |
| `--revise-penalty` | `0.02` | Advantage penalty on a candidate replaced by a valid `REVISE` |
| `--unchanged-revise-penalty` | `0.1` | Advantage penalty when `REVISE` repeats the identical action |
| `--rejection-penalty` | `0.1` | Advantage penalty when the final action is rejected by the environment |
| `--gpus IDS` | `0,1,2,3` | Physical GPU IDs used for FSDP2 training and vLLM rollout |
| `--wandb` / `--wandb-project` | off | Enable Weights & Biases logging in addition to console output |
| `--check-only` | off | Validate environment sidecars and resolved trainer config before training |

*(For HotpotQA, pass `--retrieval-url http://<host>:<port>/retrieve` if using an external Search-R1 server instead of local retrieval assets.)*

### 3.4 Step 4: Evaluate Your Trained Model

Once training finishes, pass `--model` pointing to your exported Hugging Face checkpoint directory to evaluate on any of the four benchmarks (supports both default `joint` mode and `--mode agent-only`):

```bash
# Evaluate a Joint RL checkpoint (e.g., final step 150 or any saved validation step)
bash run.sh eval alfworld Qwen2.5-7B-Instruct \
  --model runs/alfworld/Qwen2.5-7B-Instruct/joint-rl/checkpoints/global_step_150/actor/huggingface \
  --gpus 0

# Standalone Agent-Only evaluation on the same checkpoint
bash run.sh eval alfworld Qwen2.5-7B-Instruct \
  --model runs/alfworld/Qwen2.5-7B-Instruct/joint-rl/checkpoints/global_step_150/actor/huggingface \
  --mode agent-only --gpus 0

# Examples for WebShop, ScienceWorld, and HotpotQA
bash run.sh eval webshop Qwen3.5-9B \
  --model runs/webshop/Qwen3.5-9B/joint-rl/checkpoints/global_step_150/actor/huggingface --gpus 0

bash run.sh eval scienceworld Qwen2.5-7B-Instruct \
  --model runs/scienceworld/Qwen2.5-7B-Instruct/joint-rl/checkpoints/global_step_150/actor/huggingface --gpus 0

bash run.sh eval hotpotqa Qwen3.5-9B \
  --model runs/hotpotqa/Qwen3.5-9B/joint-rl/checkpoints/global_step_150/actor/huggingface --gpus 0
```

---

## 4. Repository Structure

```text
CoWISE/
├── install.sh          # Conda/Python environment & simulator dependency installer
├── run.sh              # Unified CLI entry point for download, serve, eval, sft, and joint-rl
├── requirements.txt    # Core serving and evaluation dependencies
├── rollout/            # Shared CoWISE rollout loop, prompts, and sandboxed code executor
├── sft/                # Stage 1: Cold-start full-parameter SFT launcher (VERL FSDP2)
├── joint_rl/           # Stage 2: Joint GRPO objective, step penalties, and VERL integration
├── evaluation/         # Multi-worker benchmark evaluation and local vLLM server management
└── benchmarks/         # Environment adapters, fixed task rosters, and configs for all 4 benchmarks
```

---

## Citation

If you find CoWISE useful in your research, please cite our paper:

```bibtex
@article{zong2026cowise,
  title={CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information},
  author={Zong, Qing and Guo, Yue and Tang, Zecong and Gao, Yisen and Liu, Jiayu and Liu, Yuxuan and Zhang, Zhanqiu and Guo, Yiwen and Song, Yangqiu},
  year={2026}
}
```

## License

CoWISE is released under the [Apache License 2.0](LICENSE).
