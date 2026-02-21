# NEURIPS 2025 | Generalization of Diffusion Models

Code release for our NeurIPS 2025 paper:
- OpenReview: https://openreview.net/forum?id=N4OFsehhi7
- arXiv: https://arxiv.org/abs/2506.03849

This repository contains training, evaluation, visualization, and analysis scripts for diffusion-model generalization experiments.

## Repository Layout

Main entry points:
- `run.py`: train a model
- `eval.py`: evaluate saved checkpoints
- `display.py`: generate and plot samples
- `read_results.py`: aggregate and plot saved metrics
- `topological.py`: topological run/evaluation workflow

Supporting modules are under `manage/`, `data/`, `models/`, `evaluate/`, and `generative_methods/`.

## Setup

```bash
conda create -n gdm-neurips25 python=3.10 -y
conda activate gdm-neurips25
pip install -r requirements.txt
```

## Configuration

Experiments are configured with YAML files in `configs/`.
A starter config is provided at `configs/example.yml`.

## Training

```bash
python run.py --config=example --name=<RUN_NAME>
```

Useful flags:
- `--resume`
- `--from_pretrained <checkpoint_path>`
- `--steps <N>`
- `--eval <N>`
- `--check <N>`
- `--fp16`

## Evaluation

Evaluate latest checkpoint:

```bash
python eval.py --config=example --name=<RUN_NAME> --latest_checkpoint
```

Evaluate all checkpoints on the eval schedule:

```bash
python eval.py --config=example --name=<RUN_NAME>
```

## Visualization

Generate and save samples from a run:

```bash
python display.py --folders "checkpoints/<RUN_NAME>/*" --num_images 25 --reverse_steps 1000 --output outputs
```

## Reproducibility

- Set `seed` in the YAML config for deterministic initialization/data order.
- For topological comparisons we recommend a fixed seed (`seed: 0`) across losses.

## Notes

- This public snapshot focuses on the diffusion pipeline (`method: diffusion`).
