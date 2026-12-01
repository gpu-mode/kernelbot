"""Display-name changes use one authenticated, lifetime allowance in PostgreSQL."""

import base64
import datetime
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from test_leaderboard_db import _create_submission_run, _submit_leaderboard

from libkernelbot.db_types import IdentityType
from libkernelbot.leaderboard_db import LeaderboardDB
from libkernelbot.utils import KernelBotError

USER_ID = "profile-user"
CLI_HEADERS = {"X-Popcorn-Cli-Id": "profile-cli-token"}
WEB_HEADERS = {"X-Web-Auth-Id": "profile-web-token"}


@pytest.fixture
def profile_user(database):
    with database as db:
        db.cursor.execute(
            """
            INSERT INTO leaderboard.user_info
                (id, user_name, cli_id, cli_valid, cli_auth_provider, web_auth_id)
            VALUES (%s, 'Original', %s, TRUE, 'github', %s)
            """,
            (USER_ID, CLI_HEADERS["X-Popcorn-Cli-Id"], WEB_HEADERS["X-Web-Auth-Id"]),
        )
        db.connection.commit()
    return USER_ID


@pytest.fixture
def profile_client(database, profile_user):
    from kernelbot.api.main import app, get_db

    previous_overrides = app.dependency_overrides.copy()
    # Keep real authentication and database methods, with a connection per request.
    app.dependency_overrides[get_db] = lambda: LeaderboardDB(database.url, database.ssl_mode)
    client = TestClient(app)
    try:
        yield client
    finally:
        client.close()
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)


def _profile(name, remaining):
    return {"user_id": USER_ID, "display_name": name, "renames_remaining": remaining}


def _read_profile(database, user_id=USER_ID):
    with database as db:
        db.cursor.execute(
            "SELECT user_name, display_name_changes FROM leaderboard.user_info WHERE id = %s",
            (user_id,),
        )
        name, changes = db.cursor.fetchone()
    return {"user_id": user_id, "display_name": name, "renames_remaining": 3 - changes}


def test_cli_allows_three_lifetime_renames(profile_client, database):
    assert _read_profile(database) == _profile("Original", 3)
    for name, remaining in [("  First  ", 2), ("Second", 1), ("Third", 0)]:
        response = profile_client.patch(
            "/user/profile", headers=CLI_HEADERS, json={"display_name": name}
        )
        assert response.status_code == 200
        assert response.json() == _profile(name.strip(), remaining)
        assert _read_profile(database) == response.json()

    response = profile_client.patch(
        "/user/profile", headers=CLI_HEADERS, json={"display_name": "Fourth"}
    )
    assert response.status_code == 403
    assert "3 times total" in response.json()["detail"]
    assert _read_profile(database) == _profile("Third", 0)


@pytest.mark.parametrize("display_name", ["x", "a" * 32, "café 🐱"])
def test_printable_names_and_length_boundaries(profile_client, display_name):
    response = profile_client.patch(
        "/user/profile", headers=CLI_HEADERS, json={"display_name": display_name}
    )
    assert response.status_code == 200
    assert response.json() == _profile(display_name, 2)


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"display_name": ""}, 400),
        ({"display_name": "   "}, 400),
        ({"display_name": "a" * 33}, 400),
        ({"display_name": "bad\nname"}, 400),
        ({"display_name": "bad\tname"}, 400),
        ({"display_name": "bad\x00name"}, 400),
        ({"display_name": 123}, 422),
        ({"display_name": None}, 422),
        ({}, 422),
    ],
)
def test_invalid_names_do_not_spend_allowance(profile_client, database, payload, status):
    response = profile_client.patch("/user/profile", headers=CLI_HEADERS, json=payload)
    assert response.status_code == status
    assert _read_profile(database) == _profile("Original", 3)


def test_noop_does_not_spend_allowance_even_when_exhausted(profile_client):
    for name, remaining in [("Original", 3), ("One", 2), ("Two", 1), ("Three", 0)]:
        response = profile_client.patch(
            "/user/profile", headers=CLI_HEADERS, json={"display_name": name}
        )
        assert response.status_code == 200
        response = profile_client.patch(
            "/user/profile", headers=CLI_HEADERS, json={"display_name": f"  {name}  "}
        )
        assert response.status_code == 200
        assert response.json() == _profile(name, remaining)


@pytest.mark.parametrize(
    ("headers", "status"),
    [({}, 400), ({"X-Popcorn-Cli-Id": "forged"}, 401), (WEB_HEADERS, 400)],
)
def test_rename_requires_valid_cli_authentication(profile_client, database, headers, status):
    assert (
        profile_client.patch(
            "/user/profile", headers=headers, json={"display_name": "Unauthorized"}
        ).status_code
        == status
    )
    assert _read_profile(database) == _profile("Original", 3)


def test_payload_cannot_choose_another_user_or_override_allowance(profile_client, database):
    with database as db:
        db.cursor.execute(
            "INSERT INTO leaderboard.user_info (id, user_name) VALUES ('victim', 'Victim')"
        )
        db.connection.commit()
    for extra in [{"user_id": "victim"}, {"renames_remaining": 100}, {"display_name_changes": 0}]:
        response = profile_client.patch(
            "/user/profile", headers=CLI_HEADERS, json={"display_name": "Forged", **extra}
        )
        assert response.status_code == 422
    assert _read_profile(database) == _profile("Original", 3)
    assert _read_profile(database, "victim")["display_name"] == "Victim"
    assert _read_profile(database, "victim")["renames_remaining"] == 3


def test_concurrent_last_rename_cannot_exceed_lifetime_allowance(database, profile_user):
    with database as db:
        db.rename_user(USER_ID, "First")
        db.rename_user(USER_ID, "Second")
    barrier = Barrier(2)

    def rename(name):
        with LeaderboardDB(database.url, database.ssl_mode) as db:
            barrier.wait(timeout=10)
            try:
                return "accepted", db.rename_user(USER_ID, name)
            except KernelBotError as error:
                assert error.http_code == 403
                return "limited", None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(rename, ["Concurrent A", "Concurrent B"]))
    assert sorted(status for status, _ in results) == ["accepted", "limited"]
    winner = next(profile for status, profile in results if status == "accepted")
    assert _read_profile(database) == winner
    with database as db:
        assert winner["renames_remaining"] == 0
        db.cursor.execute(
            "SELECT display_name_changes FROM leaderboard.user_info WHERE id = %s", (USER_ID,)
        )
        assert db.cursor.fetchone() == (3,)


def test_rename_updates_all_historical_rankings_without_changing_results(
    database, profile_user, task_directory
):
    boards = ["rename-first", "rename-second"]
    for board in boards:
        _submit_leaderboard(database, task_directory, name=board)
        with database as db:
            for score in (10.0, 20.0):
                submission_id = db.create_submission(
                    board,
                    "submission.py",
                    USER_ID,
                    f"code {score}",
                    datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=1),
                    user_name="Provider name",
                )
                _create_submission_run(db, submission_id, score=score)
                _create_submission_run(db, submission_id, score=score, secret=True)

    def read_entries(db):
        return [
            entry
            for board in boards
            for user in (None, USER_ID)
            for entry in db.get_leaderboard_submissions(board, "A100", user_id=user)
        ]

    def read_results(db):
        db.cursor.execute("SELECT id, user_id FROM leaderboard.submission ORDER BY id")
        submissions = db.cursor.fetchall()
        db.cursor.execute("SELECT id, submission_id, score FROM leaderboard.runs ORDER BY id")
        return submissions, db.cursor.fetchall()

    with database as db:
        before_entries = read_entries(db)
        before_results = read_results(db)
        assert len(before_entries) == 6  # One public best and two personal entries per board.
        assert all(entry["user_name"] == "Original" for entry in before_entries)
        db.rename_user(USER_ID, "Chosen name")
        assert read_entries(db) == [
            {**entry, "user_name": "Chosen name"} for entry in before_entries
        ]
        assert read_results(db) == before_results


def test_reregister_and_new_submission_preserve_chosen_name_and_allowance(
    profile_client, database, task_directory, monkeypatch
):
    from kernelbot.api import main as api

    _submit_leaderboard(database, task_directory, name="rename-persistence")
    renamed = profile_client.patch(
        "/user/profile", headers=CLI_HEADERS, json={"display_name": "Chosen name"}
    )
    assert renamed.status_code == 200
    monkeypatch.setenv("POPCORN_API_URL", "http://testserver")
    monkeypatch.setattr(
        api, "_handle_github_oauth", AsyncMock(return_value=(USER_ID, "Provider name"))
    )
    state = base64.urlsafe_b64encode(
        json.dumps({"cli_id": "replacement-cli-token", "is_reset": True}).encode()
    ).decode()
    response = profile_client.get("/auth/cli/github", params={"code": "test-code", "state": state})
    assert response.status_code == 200
    assert response.json()["user_name"] == "Chosen name"
    with database as db:
        assert db.validate_identity(CLI_HEADERS["X-Popcorn-Cli-Id"], IdentityType.CLI) is None
        assert (
            db.validate_identity("replacement-cli-token", IdentityType.CLI)["user_name"]
            == "Chosen name"
        )
        db.create_submission(
            "rename-persistence",
            "submission.py",
            USER_ID,
            "code",
            datetime.datetime.now(datetime.timezone.utc),
            user_name="Provider name",
        )
    assert _read_profile(database) == _profile("Chosen name", 2)
