"""Zero-credentials local development server and E2E smoke test for KernelBot.

Starts (or connects to) PostgreSQL, applies yoyo migrations, seeds a dev user
and a pure-Python dev leaderboard (`local_py-dev`), and serves the FastAPI API
backed by `LocalLauncher` (no Modal, GitHub, Discord, or Northflank required).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import getpass
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import psycopg2
import requests
from yoyo import get_backend, read_migrations

DEFAULT_ADMIN_TOKEN = "local-dev-admin-token"
DEFAULT_CLI_ID = "local-dev-cli-id"
DEFAULT_DEV_USER_ID = "1"
DEFAULT_DEV_USER_NAME = "devuser"
DEFAULT_LEADERBOARD_DIR = "local_py"
DEFAULT_LEADERBOARD_NAME = f"{DEFAULT_LEADERBOARD_DIR}-dev"
DOCKER_DATABASE_URL = "postgresql://postgres:postgres@127.0.0.1:5432/clusterdev"
LOCAL_PG_PORT = 5439

_PG_BIN_GLOBS = (
    "/opt/homebrew/opt/postgresql@*/bin",
    "/usr/local/opt/postgresql@*/bin",
    "/usr/lib/postgresql/*/bin",
    "/usr/pgsql-*/bin",
)


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "migrations").is_dir():
            return parent
    raise RuntimeError("Could not locate kernelbot repository root (missing src/migrations)")


def _can_connect_db(database_url: str, *, ssl_mode: str = "disable") -> bool:
    try:
        conn = psycopg2.connect(database_url, sslmode=ssl_mode, connect_timeout=2)
        conn.close()
        return True
    except psycopg2.Error:
        return False


def _wait_for_db(database_url: str, *, ssl_mode: str = "disable", timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _can_connect_db(database_url, ssl_mode=ssl_mode):
            return
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for PostgreSQL at {database_url}")


def _find_pg_bin(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for pattern in _PG_BIN_GLOBS:
        for bin_dir in sorted(Path("/").glob(pattern.lstrip("/")), reverse=True):
            candidate = bin_dir / name
            if candidate.is_file():
                return str(candidate)
    return None


def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        probe = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return probe.returncode == 0


class ManagedPostgres:
    """Starts a local PostgreSQL instance when no DATABASE_URL is reachable."""

    def __init__(self, repo_root: Path, explicit_url: str | None = None):
        self.repo_root = repo_root
        self.explicit_url = explicit_url
        self.database_url: str = ""
        self.is_managed: bool = False
        self._ssl_mode: str = "disable"
        self._pg_ctl: str | None = None
        self._pg_data: Path | None = None

    @property
    def ssl_mode(self) -> str:
        return self._ssl_mode

    def _resolve_explicit_ssl_mode(self, database_url: str) -> str:
        if os.environ.get("DISABLE_SSL"):
            return "disable"
        dsn_ssl = psycopg2.extensions.parse_dsn(database_url).get("sslmode")
        if dsn_ssl and dsn_ssl not in ("prefer", "allow"):
            return dsn_ssl
        if _can_connect_db(database_url, ssl_mode="require"):
            return "require"
        if _can_connect_db(database_url, ssl_mode="disable"):
            return "disable"
        raise RuntimeError(
            f"Cannot connect to PostgreSQL at {database_url}. "
            "Make sure PostgreSQL is running and the database exists."
        )

    @property
    def stop_hint(self) -> str | None:
        if self._pg_ctl and self._pg_data:
            return f"{self._pg_ctl} -D '{self._pg_data}' -m fast stop"
        return None

    def start(self) -> str:
        if self.explicit_url:
            self._ssl_mode = self._resolve_explicit_ssl_mode(self.explicit_url)
            if not _can_connect_db(self.explicit_url, ssl_mode=self._ssl_mode):
                raise RuntimeError(
                    f"Cannot connect to PostgreSQL at {self.explicit_url} "
                    f"(sslmode={self._ssl_mode}). Make sure PostgreSQL is running."
                )
            self.database_url = self.explicit_url
            return self.database_url

        if _can_connect_db(DOCKER_DATABASE_URL, ssl_mode="disable"):
            self.is_managed = True
            self._ssl_mode = "disable"
            self.database_url = DOCKER_DATABASE_URL
            return self.database_url

        docker_error: Exception | None = None
        if _docker_available():
            print("[local-dev] Starting PostgreSQL via docker-compose.yml...")
            try:
                subprocess.run(
                    ["docker", "compose", "up", "-d", "postgres"],
                    cwd=self.repo_root,
                    check=True,
                )
                _wait_for_db(DOCKER_DATABASE_URL, ssl_mode="disable")
                self.is_managed = True
                self._ssl_mode = "disable"
                self.database_url = DOCKER_DATABASE_URL
                return self.database_url
            except (subprocess.CalledProcessError, RuntimeError) as exc:
                docker_error = exc
                print(
                    f"[local-dev] Docker Postgres unavailable ({exc}); "
                    "trying local PostgreSQL binaries..."
                )

        initdb = _find_pg_bin("initdb")
        pg_ctl = _find_pg_bin("pg_ctl")
        createdb = _find_pg_bin("createdb")
        if initdb and pg_ctl and createdb:
            return self._start_local_pg(initdb, pg_ctl, createdb)

        extra = f"\nDocker error: {docker_error}" if docker_error else ""
        raise RuntimeError(
            "No running PostgreSQL found, Docker is unavailable, and local PostgreSQL binaries "
            "(initdb/pg_ctl) were not found.\n"
            f"Install Docker Desktop or PostgreSQL, or pass --database-url.{extra}"
        )

    def _start_local_pg(self, initdb: str, pg_ctl: str, createdb: str) -> str:
        state_dir = self.repo_root / ".local-dev"
        pg_data = state_dir / "pgdata"
        pg_log = state_dir / "postgres.log"
        state_dir.mkdir(parents=True, exist_ok=True)

        user = getpass.getuser()
        url = f"postgresql://{user}@127.0.0.1:{LOCAL_PG_PORT}/clusterdev"

        if not (pg_data / "PG_VERSION").is_file():
            print(f"[local-dev] Initializing local PostgreSQL data dir at {pg_data}...")
            subprocess.run(
                [initdb, "-D", str(pg_data), "--auth=trust", "--no-locale", "--encoding=UTF8"],
                check=True,
                stdout=subprocess.DEVNULL,
            )

        status = subprocess.run(
            [pg_ctl, "-D", str(pg_data), "status"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if status.returncode != 0:
            print(f"[local-dev] Starting local PostgreSQL on 127.0.0.1:{LOCAL_PG_PORT}...")
            # TCP-only (-k '') avoids Unix socket path-length limits and spaces in repo paths.
            opts = f"-h 127.0.0.1 -p {LOCAL_PG_PORT} -k '' -c timezone=UTC"
            subprocess.run(
                [pg_ctl, "-D", str(pg_data), "-l", str(pg_log), "-o", opts, "-w", "start"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            self._pg_ctl = pg_ctl
            self._pg_data = pg_data

        # Ensure the `clusterdev` database exists.
        if not _can_connect_db(url, ssl_mode="disable"):
            subprocess.run(
                [createdb, "-h", "127.0.0.1", "-p", str(LOCAL_PG_PORT), "-U", user, "clusterdev"],
                check=True,
            )
        _wait_for_db(url, ssl_mode="disable")
        self.is_managed = True
        self.database_url = url
        return url

    def stop(self) -> None:
        if self._pg_ctl and self._pg_data:
            print("[local-dev] Stopping managed local PostgreSQL...")
            subprocess.run(
                [self._pg_ctl, "-D", str(self._pg_data), "-m", "fast", "stop"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            self._pg_ctl = None
            self._pg_data = None


def apply_migrations(database_url: str, repo_root: Path) -> int:
    migrations_dir = repo_root / "src" / "migrations"
    backend = get_backend(database_url)
    try:
        migrations = read_migrations(str(migrations_dir))
        with backend.lock():
            pending = backend.to_apply(migrations)
            count = len(pending)
            if count:
                backend.apply_migrations(pending)
        return count
    finally:
        backend.connection.close()


def seed_local_dev_db(database_url: str, repo_root: Path, cli_id: str, *, ssl_mode: str) -> None:
    from libkernelbot.leaderboard_db import LeaderboardDB
    from libkernelbot.task import make_task_definition

    db = LeaderboardDB(url=database_url, ssl_mode=ssl_mode)
    with db:
        db.cursor.execute(
            """
            INSERT INTO leaderboard.user_info (id, user_name, cli_id, cli_valid)
            VALUES (%s, %s, %s, TRUE)
            ON CONFLICT (id) DO UPDATE
            SET cli_id = EXCLUDED.cli_id, cli_valid = TRUE
            """,
            (DEFAULT_DEV_USER_ID, DEFAULT_DEV_USER_NAME, cli_id),
        )
        db.connection.commit()

        existing = [lb["name"] for lb in db.get_leaderboards()]
        if DEFAULT_LEADERBOARD_NAME not in existing:
            definition = make_task_definition(repo_root / "examples" / DEFAULT_LEADERBOARD_DIR)
            deadline = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365)
            db.create_leaderboard(
                name=DEFAULT_LEADERBOARD_NAME,
                deadline=deadline,
                definition=definition,
                creator_id=0,
                forum_id=-1,
                gpu_types=definition.gpus,
                visibility="public",
            )


def _pick_free_port(host: str) -> int:
    infos = socket.getaddrinfo(host, 0, type=socket.SOCK_STREAM)
    family, socktype, proto, _, sockaddr = infos[0]
    with socket.socket(family, socktype, proto) as sock:
        sock.bind(sockaddr)
        return sock.getsockname()[1]


def _format_base_url(host: str, port: int) -> str:
    if host == "0.0.0.0":
        client_host = "127.0.0.1"
    elif host == "::":
        client_host = "[::1]"
    elif ":" in host and not host.startswith("["):
        client_host = f"[{host}]"
    else:
        client_host = host
    return f"http://{client_host}:{port}"


def _run_smoke_checks(
    base_url: str,
    repo_root: Path,
    cli_id: str,
    admin_token: str,
    server_failed: callable,
) -> None:
    # 1. Wait for /health
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if server_failed():
            raise RuntimeError("API server exited before becoming healthy")
        try:
            r = requests.get(f"{base_url}/health", timeout=2)
            if r.status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(0.2)
    else:
        raise RuntimeError(f"API server did not become healthy at {base_url}/health")

    # 2. Seeded leaderboard is listed
    lbs = requests.get(f"{base_url}/leaderboards", timeout=5)
    lbs.raise_for_status()
    lb_names = [lb["name"] for lb in lbs.json()]
    assert DEFAULT_LEADERBOARD_NAME in lb_names, f"Missing {DEFAULT_LEADERBOARD_NAME} in {lb_names}"

    # 3. Queue a ranked submission through BackgroundSubmissionManager -> LocalLauncher -> DB
    submission_path = repo_root / "examples" / DEFAULT_LEADERBOARD_DIR / "submission.py"
    with submission_path.open("rb") as fh:
        sub_resp = requests.post(
            f"{base_url}/submission/{DEFAULT_LEADERBOARD_NAME}/B200/leaderboard",
            headers={"X-Popcorn-Cli-Id": cli_id},
            files={"file": ("submission.py", fh, "text/x-python")},
            timeout=10,
        )
    assert sub_resp.status_code == 202, f"Expected 202, got {sub_resp.status_code}: {sub_resp.text}"
    sub_id = sub_resp.json()["details"]["id"]

    # 4. Poll until background worker completes public + secret ranked runs
    poll_deadline = time.monotonic() + 30.0
    detail = None
    while time.monotonic() < poll_deadline:
        r = requests.get(
            f"{base_url}/user/submissions/{sub_id}",
            headers={"X-Popcorn-Cli-Id": cli_id},
            timeout=5,
        )
        r.raise_for_status()
        detail = r.json()
        if detail["done"] and detail["job"]["status"] in ("succeeded", "failed", "timed_out", "hacked"):
            break
        time.sleep(0.25)
    assert detail is not None and detail["job"]["status"] == "succeeded", (
        f"Submission {sub_id} did not succeed: {detail}"
    )
    lb_runs = [
        run for run in detail["runs"]
        if run["mode"] == "leaderboard" and not run["secret"] and run["passed"]
    ]
    assert lb_runs and float(lb_runs[0]["score"]) > 0, f"Missing passing scored run: {detail}"
    sub_score = float(lb_runs[0]["score"])

    # 5. Verify dev user is ranked on leaderboard (best score across runs <= this submission's score)
    ranked = requests.get(f"{base_url}/submissions/{DEFAULT_LEADERBOARD_NAME}/B200", timeout=5)
    ranked.raise_for_status()
    user_entries = [
        entry for entry in ranked.json()
        if str(entry.get("user_id")) == DEFAULT_DEV_USER_ID
    ]
    assert user_entries, f"User {DEFAULT_DEV_USER_ID} missing from rankings: {ranked.json()}"
    best_entry = user_entries[0]
    assert (
        best_entry["submission_id"] == sub_id
        or float(best_entry["submission_score"]) <= sub_score
    ), f"Unexpected ranking entry {best_entry} for submission {sub_id} ({sub_score})"

    # 6. Verify Modal NCU profiling remains disabled (HTTP 503)
    with submission_path.open("rb") as fh:
        prof = requests.post(
            f"{base_url}/profile/{DEFAULT_LEADERBOARD_NAME}/B200",
            headers={"X-Popcorn-Cli-Id": cli_id},
            files={"file": ("submission.py", fh, "text/x-python")},
            timeout=5,
        )
    assert prof.status_code == 503, f"Expected 503 on Modal profile, got {prof.status_code}: {prof.text}"

    # 7. Verify admin API works with local token
    stats = requests.get(
        f"{base_url}/admin/stats",
        headers={"Authorization": f"Bearer {admin_token}"},
        timeout=5,
    )
    stats.raise_for_status()
    assert stats.json()["status"] == "ok"


async def _serve_and_smoke(
    host: str,
    port: int,
    repo_root: Path,
    cli_id: str,
    admin_token: str,
) -> None:
    from kernelbot.api.main import (
        init_api,
        init_application_validation_service,
        init_background_submission_manager,
    )
    from kernelbot.main import create_backend, create_uvicorn_server
    from libkernelbot.application_validation import ApplicationValidationService
    from libkernelbot.background_submission_manager import BackgroundSubmissionManager

    backend = create_backend(debug_mode=True, local_runner=True)
    init_api(backend)
    manager = init_background_submission_manager(BackgroundSubmissionManager(backend))
    await manager.start()
    validation_service = init_application_validation_service(
        ApplicationValidationService(backend, enabled=False)
    )
    await validation_service.start()

    server = create_uvicorn_server(host=host, port=port)
    serve_task = asyncio.create_task(server.serve())
    base_url = _format_base_url(host, port)
    try:
        await asyncio.to_thread(
            _run_smoke_checks,
            base_url,
            repo_root,
            cli_id,
            admin_token,
            serve_task.done,
        )
    finally:
        server.should_exit = True
        await serve_task
        await validation_service.stop()
        await manager.stop()


def _print_banner(base_url: str, database_url: str, cli_id: str, admin_token: str) -> None:
    print("\n" + "=" * 72)
    print("KernelBot local dev server ready (real run_eval subprocess runner)")
    print(f"  API URL:      {base_url}")
    print(f"  Database:     {database_url}")
    print(f"  CLI ID:       {cli_id} (user: {DEFAULT_DEV_USER_NAME})")
    print(f"  Admin token:  {admin_token}")
    print(f"  Leaderboard:  {DEFAULT_LEADERBOARD_NAME} (GPUs: B200, H100, A100, MI300)")
    print("")
    print("Quick test commands:")
    print(
        f"  curl -s -X POST {base_url}/submission/{DEFAULT_LEADERBOARD_NAME}/B200/leaderboard \\\n"
        f"    -H 'X-Popcorn-Cli-Id: {cli_id}' \\\n"
        f"    -F 'file=@examples/{DEFAULT_LEADERBOARD_DIR}/submission.py'"
    )
    print(f"  curl -s {base_url}/submissions/{DEFAULT_LEADERBOARD_NAME}/B200")
    print(f"  curl -s {base_url}/admin/stats -H 'Authorization: Bearer {admin_token}'")
    print("=" * 72 + "\n", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run KernelBot locally end-to-end without GitHub, Modal, Discord, or Northflank."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL"),
        help="Existing PostgreSQL URL (otherwise auto-starts Docker or local Postgres)",
    )
    parser.add_argument(
        "--admin-token",
        default=os.environ.get("ADMIN_TOKEN") or DEFAULT_ADMIN_TOKEN,
        help=f"Admin bearer token (default: {DEFAULT_ADMIN_TOKEN})",
    )
    parser.add_argument(
        "--cli-id",
        default=DEFAULT_CLI_ID,
        help=f"Seeded X-Popcorn-Cli-Id value (default: {DEFAULT_CLI_ID})",
    )
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="Bootstrap PostgreSQL, apply migrations, seed dev data, and exit (leaves Postgres running)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Start server, run end-to-end HTTP + DB + worker + run_eval smoke checks, and exit",
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root()
    pg = ManagedPostgres(repo_root, explicit_url=args.database_url)
    keep_pg_running = False

    def _handle_sigterm(signum, frame):
        raise SystemExit(0)

    previous_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        database_url = pg.start()
        applied = apply_migrations(database_url, repo_root)
        print(f"[local-dev] PostgreSQL ready ({applied} migration(s) applied).")
        seed_local_dev_db(database_url, repo_root, args.cli_id, ssl_mode=pg.ssl_mode)
        print(f"[local-dev] Seeded user '{DEFAULT_DEV_USER_NAME}' and leaderboard '{DEFAULT_LEADERBOARD_NAME}'.")

        if args.seed_only:
            keep_pg_running = True
            print(f"DATABASE_URL={database_url}")
            if pg.stop_hint:
                print(f"[local-dev] PostgreSQL left running. Stop it with: {pg.stop_hint}")
            return 0

        # Configure env BEFORE importing kernelbot.env / kernelbot.main (env is read at import time).
        os.environ["DATABASE_URL"] = database_url
        os.environ["DISABLE_SSL"] = "1" if pg.ssl_mode == "disable" else ""
        os.environ["ADMIN_TOKEN"] = args.admin_token
        os.environ["PROBLEM_DEV_DIR"] = str(repo_root / "examples")
        os.environ["APPLICATION_VALIDATION_ENABLED"] = "false"

        if args.smoke:
            port = _pick_free_port(args.host) if args.port == 8000 else args.port
            base_url = _format_base_url(args.host, port)
            print(f"[local-dev] Running E2E smoke test on {base_url}...")
            asyncio.run(
                _serve_and_smoke(
                    args.host,
                    port,
                    repo_root,
                    args.cli_id,
                    args.admin_token,
                )
            )
            print("[local-dev] E2E smoke test PASSED.")
            return 0

        from kernelbot.main import start_api_only

        _print_banner(_format_base_url(args.host, args.port), database_url, args.cli_id, args.admin_token)
        asyncio.run(
            start_api_only(
                debug_mode=True,
                local_runner=True,
                host=args.host,
                port=args.port,
            )
        )
        return 0
    except KeyboardInterrupt:
        print("\n[local-dev] Shutting down...")
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        if not keep_pg_running:
            pg.stop()


if __name__ == "__main__":
    sys.exit(main())
