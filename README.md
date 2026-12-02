# LAWA

> **Latent Action as Intention Enables Efficient Future Imagination for World Action Models**
>
> AAAI 2027
> 
> [Paper](https://arxiv.org/pdf/2608.24882) · [Project page](https://getterupper.github.io/LAWA/)

We present **LAWA**, a WAM architecture that treats compact latent actions as future intentions, enabling efficient test-time future imagination without generating future observations.

LAWA achieves **65.6%** RoboCasa few-shot success, **80.8%** RoboCasa full-data success, and **74.4%** LIBERO-Plus zero-shot success.

![LAWA overview](docs/assets/teaser.png)

## Contents

- [Method](#method)
- [Getting started](#getting-started)
- [Model zoo](#model-zoo)
- [Prepare data and weights](#prepare-data-and-weights)
- [Training](#training)
- [Evaluation](#evaluation)
- [Acknowledgements and license](#acknowledgements-and-license)
- [Citation](#citation)

## Method

![LAWA architecture](docs/assets/main.png)

The video branch supplies training supervision. The latent-action expert predicts a temporally structured intention, and the action expert attends to it while denoising an action chunk. The attention mask prevents future observations from leaking into the deployed policy.


## Getting started

Use Python 3.10 and a PyTorch build compatible with your accelerator. Install the package, the simulator dependencies required by your benchmark, and a compatible LIBERO-Plus checkout for its zero-shot evaluator.

```bash
conda create -n lawa python=3.10 -y
conda activate lawa
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .

export PYTHONPATH="$PWD:$PWD/src"
export DIFFSYNTH_MODEL_BASE_PATH=checkpoints
```

On a PPU host, set `PPU_SDK_ROOT` to the SDK installation directory, then activate it only in the current shell before launching training or evaluation:

```bash
source "$PPU_SDK_ROOT/envsetup.sh" cuda
```

| Directory | Contents |
| --- | --- |
| `src/lawa/` | LAWA policy, Wan 2.2 backbone, datasets, and trainer |
| `laq/` | Frozen latent-action tokenizer and checkpoint loader |
| `configs/` | RoboCasa and LIBERO training and evaluation settings |
| `scripts/` | Embedding, training, and evaluation launchers |
| `experiments/robotcasa/` | RoboCasa policy server and simulator adapter |
| `experiments/libero_plus/` | LIBERO-Plus zero-shot evaluator |
| `third_party/dinov2/` | Minimal vendored DINOv2 implementation |

## Model zoo

| Model | Config | Hugging Face |
| --- | --- | --- |
| LAWA RoboCasa full-data | `configs/task/robocasa_full.yaml` | Coming soon... 🏗️ 🚧 🔨 |
| LAWA RoboCasa few-shot | `configs/task/robocasa_fewshot.yaml` | Coming soon... 🏗️ 🚧 🔨 |
| LAWA LIBERO / LIBERO-Plus | `configs/task/libero.yaml` | Coming soon... 🏗️ 🚧 🔨 |

## Prepare data and weights

Place assets under the following relative paths. `data/` and `checkpoints/` are ignored by Git.

| Path | Purpose |
| --- | --- |
| `checkpoints/Wan-AI/` | Wan 2.2-TI2V-5B components |
| `checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt` | Action expert initialization |
| `checkpoints/LatentActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt` | Latent-action expert initialization |
| `checkpoints/laq.pt` | frozen tokenizer |
| `checkpoints/dinov2_vitb14_reg4_pretrain.pth` | Tokenizer image encoder |
| `data/PhysicalAI-Robotics-GR00T-Teleop-Sim_LeRobot-AugPosRot-Correct_lerobot_v21/` | RoboCasa LeRobot data |
| `data/libero_mujoco3.3.2/` | LIBERO LeRobot data |
| `third_party/LIBERO-plus/` | LIBERO-Plus benchmark checkout |

The exact RoboCasa and LIBERO dataset entries are in `configs/data/robocasa.yaml` and `configs/data/libero.yaml`. Build text embedding caches before policy training.

### LAQ tokenizer pre-training — TODO

Coming soon... 🏗️ 🚧 🔨

## Training

Run from the repository root after preparing the data, caches, and checkpoints. Set `--num_processes` to the available accelerator count.

### RoboCasa full-data

```bash
python scripts/precompute_text_embeds.py task=robocasa_full  # if needed
accelerate launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml --num_processes 4 scripts/train.py task=robocasa_full
```

### RoboCasa few-shot

```bash
python scripts/precompute_text_embeds.py task=robocasa_fewshot  # if needed
accelerate launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml --num_processes 4 scripts/train.py task=robocasa_fewshot
```

### LIBERO policy

```bash
python scripts/precompute_text_embeds.py task=libero  # if needed
accelerate launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml --num_processes 4 scripts/train.py task=libero
```

Training outputs go to `runs/`. W&B logging is disabled in the default configuration.

## Evaluation

All commands below use paths relative to the repository root.

### RoboCasa

The launcher starts one policy server per GPU and evaluates the 24 tasks in `experiments/robotcasa/tasks.txt` in parallel waves. It defaults to eight GPUs, with three waves of eight tasks. Use `LAWA_PYTHON` and `ROBOCASA_PYTHON` when the policy and simulator use different Python environments.

```bash
NUM_GPUS=8 N_EPISODES=50 bash scripts/eval_robocasa.sh checkpoints/lawa_robocasa_full.pt checkpoints/robocasa_dataset_stats.json
```

For the few-shot checkpoint, replace the checkpoint argument with `checkpoints/lawa_robocasa_fewshot.pt`.
`START_GPU_ID` and `BASE_PORT` control GPU and port ranges.

### LIBERO-Plus

The default command launches all four suites concurrently on eight GPUs, with two workers per suite. Each worker evaluates a disjoint range of tasks. Set `NUM_TRIALS` to the evaluation protocol's episode count.

```bash
GPU_IDS=0,1,2,3,4,5,6,7 NUM_TRIALS=1 bash scripts/eval_libero_plus.sh checkpoints/lawa_libero.pt
```

Evaluation results go to `evaluate_results/` by default. Set `EVAL_OUTPUT_DIR` to use a different output directory.
To run a single suite, pass its name and GPU IDs after the checkpoint, for example `bash scripts/eval_libero_plus.sh checkpoints/lawa_libero.pt libero_spatial 0`.

## Acknowledgements and license

LAWA uses Wan 2.2, DINOv2, RoboCasa, and LIBERO-Plus. The policy code retains its MIT license and upstream copyright notice in `LICENSE`; vendored DINOv2 code retains its Apache 2.0 license in `third_party/dinov2/LICENSE`. Datasets, benchmark installations, and model weights have their own licenses.

We thank the Fast-WAM team for releasing their codebase.

## Citation

```
@article{li2026latent,
  title={Latent action as intention enables efficient future imagination for world action models},
  author={Li, Xiang and Zheng, Yupeng and Gu, Songen and Ma, Huailiang and Yu, Feng and Zheng, Yuhang and Nie, Xian and Yuan, Shanshuai and Zang, Yujie and Li, Weize and others},
  journal={arXiv preprint arXiv:2608.24882},
  year={2026}
}
```
