# KernelBot

Backend service for the GPU Mode kernel competition platform.

**For users:** Submit kernels via the [popcorn-cli](https://github.com/gpu-mode/popcorn-cli).

**For problem authors:** See [reference-kernels](https://github.com/gpu-mode/reference-kernels) for problem configuration and examples.

Each user can submit up to **100 jobs per Pacific calendar day**, shared across all
leaderboards, GPUs, and submission modes. The allowance resets at midnight Pacific
time. Accepted submissions count even if evaluation fails or the submission is
deleted. Existing per-leaderboard hourly limits also apply.

## Local Development

### Prerequisites

- Python 3.11+
- PostgreSQL
- A Discord bot application (optional, for Discord integration - see [docs/discord.md](docs/discord.md))

### Clone and Install

```bash
git clone https://github.com/gpu-mode/discord-cluster-manager.git
cd discord-cluster-manager
pip install -e .
```

### Database Setup

Create a local Postgres database and apply migrations:

```bash
psql -U postgres -c "CREATE DATABASE clusterdev;"
yoyo apply src/migrations -d postgresql://user:password@localhost/clusterdev
```

See [docs/database.md](docs/database.md) for migration patterns and creating new migrations.

Users can change their display name up to three times total through `popcorn rename "New Name"`.
The name applies to all past and future submissions. Invalid requests and requests to keep the
same name do not use a change. `PATCH /user/profile` accepts `{"display_name": "New Name"}`
using existing CLI authentication and returns the saved name and remaining changes.
Names are trimmed and must contain 1–32 printable characters.

For production incident triage, see [docs/production-debugging.md](docs/production-debugging.md).
For nightly end-to-end kernel checks, see
[docs/application-validation.md](docs/application-validation.md).
For CPU compilation coverage and the proposed separation of preparation from
GPU evaluation, see [docs/cpu-preflight-harness.md](docs/cpu-preflight-harness.md).

### Environment Variables

Create a `.env` file:

```bash
# Required
GITHUB_TOKEN=           # GitHub PAT with repo and workflow scopes
GITHUB_REPO=gpu-mode/discord-cluster-manager
PROBLEMS_REPO=gpu-mode/reference-kernels
DATABASE_URL=postgresql://user:password@localhost/clusterdev

# Optional - defaults shown
GITHUB_WORKFLOW_BRANCH=main
PROBLEM_DEV_DIR=examples
DISABLE_SSL=1           # Set for local development
GITHUB_TOKEN_BACKUP=    # Fallback token for rate limiting
ADMIN_TOKEN=            # Token for admin API endpoints
APPLICATION_VALIDATION_ENABLED=true

# Discord bot (only needed if testing Discord integration)
# See docs/discord.md for setup instructions
DISCORD_TOKEN=
DISCORD_DEBUG_TOKEN=
DISCORD_CLUSTER_STAGING_ID=
DISCORD_DEBUG_CLUSTER_STAGING_ID=

# CLI OAuth (only needed if running CLI against local instance)
CLI_DISCORD_CLIENT_ID=
CLI_DISCORD_CLIENT_SECRET=
CLI_TOKEN_URL=
CLI_GITHUB_CLIENT_ID=
CLI_GITHUB_CLIENT_SECRET=
```

### Run the Bot

```bash
python src/kernelbot/main.py --debug
```

Use `/verifyruns` to test GitHub Actions integration and `/verifydb` to check database connectivity.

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
