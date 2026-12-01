"""Track each user's lifetime display-name change allowance."""

from yoyo import step

__depends__ = {"20261130_01_daily-submission-limit"}

steps = [
    step(
        """
        ALTER TABLE leaderboard.user_info
            ADD COLUMN display_name_changes INTEGER NOT NULL DEFAULT 0
            CHECK (display_name_changes BETWEEN 0 AND 3)
        """,
        "ALTER TABLE leaderboard.user_info DROP COLUMN display_name_changes",
    ),
]
