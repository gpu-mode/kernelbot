# KernelBot

Backend service for the GPU Mode kernel competition platform.

**For users:** Submit kernels via the [popcorn-cli](https://github.com/gpu-mode/popcorn-cli).

**For problem authors:** See [reference-kernels](https://github.com/gpu-mode/reference-kernels) for problem configuration and examples.

Each user can submit up to **100 jobs per Pacific calendar day**, shared across all
leaderboards, GPUs, and submission modes. The allowance resets at midnight Pacific
time. Accepted submissions count even if evaluation fails or the submission is
deleted. Existing per-leaderboard hourly limits also apply.

## Local Development

You can run KernelBot end-to-end locally — FastAPI API, background worker
queue, real `run_eval` subprocess evaluation, scoring, and PostgreSQL — **with
no GitHub token, Modal account, Discord bot, or Northflank setup**.

### Prerequisites

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- Docker **or** local PostgreSQL

### Quick Start

```bash
git clone https://github.com/gpu-mode/kernelbot.git
cd kernelbot
uv sync --extra dev

# Starts PostgreSQL (Docker or local Postgres), runs migrations, seeds a dev
# user + zero-GPU `local_py-dev` leaderboard, and starts the API on :8000
uv run kernelbot-dev
```

Run the built-in end-to-end smoke check at any time:

```bash
uv run kernelbot-dev --smoke
```

See [docs/local-dev.md](docs/local-dev.md) for the contributor guide
(**production vs. local dev** breakdown and what local covers), testing with
`curl` or `popcorn-cli`, running DB tests with or without Docker, and opting
into Discord / Modal / GitHub Actions when testing those integrations explicitly.
See [docs/database.md](docs/database.md) for migration patterns and creating new migrations.

Users can change their display name up to three times total through `popcorn rename "New Name"`.
The name applies to all past and future submissions. Invalid requests and requests to keep the
same name do not use a change. `PATCH /user/profile` accepts `{"display_name": "New Name"}`
using existing CLI authentication and returns the saved name and remaining changes.
Names are trimmed and must contain 1–32 printable characters.

For production incident triage, see [docs/production-debugging.md](docs/production-debugging.md).
For nightly end-to-end kernel checks, see
[docs/application-validation.md](docs/application-validation.md).

## Adding GPUs to the Cluster

To donate a GPU, contact us to become a CI admin and add an org-level runner at https://github.com/organizations/gpu-mode/settings/actions/runners

## License

This project is licensed under the [June 9 Researcher Reciprocity License](LICENSE).

The license adapts the Open RAIL-S structure and adds one specific use restriction: training, fine-tuning, distillation, synthetic-data generation for training, embedding for training, or otherwise using this project to improve an AI model or AI service requires Researcher Reciprocity.

> If you train on it, you let us generate.

Covered AI model and service providers may not use this project while imposing terms that prevent GPU Mode, project contributors, or authorized researchers from generating outputs, evaluating models, benchmarking, publishing research, or exploring their own research ideas on materially equal terms to ordinary users.

## Acknowledgements

- Modal for credits
- Northflank for hosting the kernelbot service
- AMD for sponsoring an MI250 node
- NVIDIA for sponsoring an H100 node
- Nebius for credits and an H100 node

## Citation

```bibtex
@inproceedings{
  kernelbot2025,
  title={KernelBot: A Competition Platform for Writing Heterogeneous {GPU} Code},
  author={Alex L Zhang and Matej Sirovatka and Erik Schultheis and Benjamin Horowitz and Mark Saroufim},
  note={Equal Contribution},
  booktitle={Championing Open-source Development in ML Workshop @ ICML25},
  year={2025},
  url={https://openreview.net/forum?id=bq9U4dmuyJ}
}
```
