# Contributor Guide & Local Development

You can develop and test KernelBot end-to-end on your laptop with **no GitHub
token, no Modal account, no Discord bot, and no Northflank access**.

Local dev is **not** a mock server or a parallel backend: `--local-runner` swaps
only the remote GPU transport (`ModalLauncher` / `GitHubLauncher`) for
`LocalLauncher`, which executes the exact same `libkernelbot.run_eval.run_config`
pipeline in an isolated child subprocess.

## Production vs. Local Dev (and why local is mostly fine)

| Layer | Production | Local dev (`uv run kernelbot-dev`) | Same codepath? |
| --- | --- | --- | --- |
| **HTTP API, auth, validation, rate limits** (`src/kernelbot/api/`) | FastAPI + Uvicorn on Northflank | FastAPI + Uvicorn on `127.0.0.1:8000` | Yes |
| **Background queue, workers, heartbeats, timeouts** (`BackgroundSubmissionManager`) | Async worker pool writing job status to Postgres | Async worker pool writing job status to Postgres | Yes |
| **Database, migrations, rankings, secret-run hiding** (`LeaderboardDB`, `src/migrations/`) | Managed PostgreSQL | Local PostgreSQL (Docker or local `postgres`) with all migrations | Yes |
| **Task config, evaluator protocol, scoring, reports** (`task.py`, `run_eval.py`, `submission.py`, `report.py`) | `run_eval.run_config` in a remote worker | `run_eval.run_config` in a local child subprocess | Yes |
| **Compute transport** (`src/libkernelbot/launchers/`) | Modal (NVIDIA GPUs) & GitHub Actions (AMD / self-hosted NVIDIA) | `LocalLauncher` (local subprocess, no GPU required for `local_py-dev`) | Transport only |
| **Discord bot & OAuth** (`src/kernelbot/cogs/`) | Live Discord bot + Discord/GitHub OAuth | Skipped (`--api-only`) with a seeded `X-Popcorn-Cli-Id` user | Skipped |
| **Hosting / deploy** | Northflank (`Procfile`) | Local process | Skipped |

### Why this is enough for most contributions

Because everything except remote GPU dispatch and Discord plumbing runs the
exact production code against real PostgreSQL, you can build and verify almost
all KernelBot changes locally:

- API endpoints, CLI/web/admin auth, closed leaderboards, invite codes, and
  display-name renames
- Database migrations (`src/migrations/`), SQL queries, leaderboard rankings,
  daily/hourly rate limits, and secret-run failure hiding
- Submission preparation (`prepare_submission`), `#!POPCORN` directives,
  `BackgroundSubmissionManager` lifecycle, scoring (`compute_score`), and
  report formatting
- Core evaluation protocol (`run_eval.py`, `POPCORN_FD`) and end-to-end
  `popcorn-cli` integration
- KernelGuard pre-check wiring (`KERNELGUARD_ENABLED=1`)

### When you DO need real external services

External contributors do **not** need cloud credentials to open a PR, but a few
areas cannot be fully verified without real external infrastructure (maintainers
can run these checks on your PR):

- **Modal image builds, PCH caches, CPU precompile, or `src/runners/modal_runner.py`**
  — requires Modal (`pytest -m integration tests/test_modal.py`).
- **GitHub Actions dispatch or ARC AMD/NVIDIA runner workflows**
  (`launchers/github.py`, `.github/workflows/`) — requires GitHub runners.
- **Discord slash commands, embeds, modals, or role setup** (`src/kernelbot/cogs/`)
  — requires a test Discord application and staging server (see
  [docs/discord.md](discord.md)).
- **Real GPU kernel correctness, hardware counters, or CUDA/ROCm performance**
  — requires a real GPU (a local GPU machine works directly with `kernelbot-dev`,
  otherwise Modal or GitHub runners).

## Quick start

Prerequisites: Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and either
Docker or local PostgreSQL (`brew install postgresql@16` on macOS, or
`apt install postgresql` on Debian/Ubuntu).

```bash
uv sync --extra dev
uv run kernelbot-dev
```

`kernelbot-dev` automatically:
1. Connects to `$DATABASE_URL` if set, otherwise starts PostgreSQL via
   `docker-compose.yml` (if Docker is running) or a repo-local PostgreSQL
   instance under `.local-dev/pgdata` (if `initdb`/`pg_ctl` are installed).
2. Applies all `yoyo` migrations from `src/migrations/`.
3. Seeds a dev user (`cli_id: local-dev-cli-id`) and a zero-GPU pure-Python
   dev leaderboard (`local_py-dev` from `examples/local_py/`, supporting `B200`,
   `H100`, `A100`, and `MI300`).
4. Starts the FastAPI API + `BackgroundSubmissionManager` on
   `http://127.0.0.1:8000` with `ADMIN_TOKEN=local-dev-admin-token`.

### One-command E2E smoke test

Verify the full HTTP → worker queue → `run_eval` subprocess → PostgreSQL
ranking pipeline in a couple of seconds:

```bash
uv run kernelbot-dev --smoke
```

### Submitting against the local server

With `curl`:

```bash
# Queue a ranked submission (runs both public and secret seeds locally)
curl -s -X POST http://127.0.0.1:8000/submission/local_py-dev/B200/leaderboard \
  -H 'X-Popcorn-Cli-Id: local-dev-cli-id' \
  -F 'file=@examples/local_py/submission.py'

# Poll submission status and diagnostics
curl -s http://127.0.0.1:8000/user/submissions/1 \
  -H 'X-Popcorn-Cli-Id: local-dev-cli-id'

# Check rankings
curl -s http://127.0.0.1:8000/submissions/local_py-dev/B200

# Admin endpoint
curl -s http://127.0.0.1:8000/admin/stats \
  -H 'Authorization: Bearer local-dev-admin-token'
```

With `popcorn-cli`:

```bash
# Back up ~/.popcorn.yaml first if you use production Popcorn
cp ~/.popcorn.yaml ~/.popcorn.yaml.bak 2>/dev/null || true
echo "cli_id: local-dev-cli-id" > ~/.popcorn.yaml

export POPCORN_API_URL=http://127.0.0.1:8000
export POPCORN_ADMIN_TOKEN=local-dev-admin-token
popcorn submit --leaderboard local_py-dev --gpu B200 --mode leaderboard --no-tui examples/local_py/submission.py
popcorn submissions list --leaderboard local_py-dev
popcorn admin stats

# Restore ~/.popcorn.yaml when done
mv ~/.popcorn.yaml.bak ~/.popcorn.yaml 2>/dev/null || true
```

## Before opening a PR

```bash
# 1. Lint (exact CI command)
uv run ruff check . --exclude examples/ --line-length 120

# 2. Unit + PostgreSQL tests (uses docker-compose.test.yml when Docker is running)
uv run pytest -m "not integration" -v

# 3. Real E2E smoke test
uv run kernelbot-dev --smoke
```

### Running PostgreSQL tests without Docker

If you have local PostgreSQL instead of Docker, point `KERNELBOT_TEST_DATABASE_URL`
at a scratch database running in UTC (tables are truncated before/after every test):

```bash
createdb kernelbot_test
KERNELBOT_TEST_DATABASE_URL="postgresql://$(whoami)@127.0.0.1:5432/kernelbot_test" \
  uv run pytest -m "not integration" -v
```

## Testing with real GPU / Discord / GitHub runners

When you explicitly want to test external integrations:

- **API + real Modal/GitHub runners (no Discord):** set `DATABASE_URL`,
  `GITHUB_TOKEN`, `GITHUB_REPO`, and run `uv run python -m kernelbot.main --api-only`.
- **Full Discord bot:** see [docs/discord.md](discord.md) and run
  `uv run python -m kernelbot.main --debug`.
- **Live Modal integration tests:** `uv run pytest -m integration tests/test_modal.py -v`.
- **Local GPU machine:** `uv run kernelbot-dev` runs `run_eval.run_config`
  directly on your machine, so if you have local CUDA/ROCm + PyTorch you can
  also create GPU dev leaderboards (`POST /admin/leaderboards`) and execute them
  locally.

### Environment variables (external integrations)

None of these are required for `uv run kernelbot-dev`. They are only needed when
running `kernelbot.main` without `--local-runner` or testing external services:

- **Core / GitHub:** `DATABASE_URL`, `DISABLE_SSL`, `GITHUB_TOKEN`,
  `GITHUB_TOKEN_BACKUP`, `GITHUB_REPO`, `GITHUB_WORKFLOW_BRANCH`,
  `PROBLEMS_REPO`, `PROBLEM_DEV_DIR`, `ADMIN_TOKEN`,
  `APPLICATION_VALIDATION_ENABLED`.
- **Discord bot:** `DISCORD_TOKEN`, `DISCORD_DEBUG_TOKEN`,
  `DISCORD_CLUSTER_STAGING_ID`, `DISCORD_DEBUG_CLUSTER_STAGING_ID` (see
  [docs/discord.md](discord.md)).
- **CLI OAuth:** `CLI_DISCORD_CLIENT_ID`, `CLI_DISCORD_CLIENT_SECRET`,
  `CLI_TOKEN_URL`, `CLI_GITHUB_CLIENT_ID`, `CLI_GITHUB_CLIENT_SECRET`.
