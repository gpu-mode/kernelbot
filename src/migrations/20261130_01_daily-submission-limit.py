"""Track the shared per-user submission allowance for each Pacific calendar day."""

from yoyo import step

__depends__ = {"20260726_01_application-validation"}

steps = [
    step(
        """
        ALTER TABLE leaderboard.user_info
            ADD COLUMN submission_count_date DATE,
            ADD COLUMN daily_submission_count INTEGER NOT NULL DEFAULT 0;

        UPDATE leaderboard.user_info u
        SET submission_count_date = (CURRENT_TIMESTAMP AT TIME ZONE 'America/Los_Angeles')::date,
            daily_submission_count = recent.submissions
        FROM (
            SELECT user_id, COUNT(*) AS submissions
            FROM leaderboard.submission
            WHERE submission_time >= (
                date_trunc('day', CURRENT_TIMESTAMP AT TIME ZONE 'America/Los_Angeles')
                AT TIME ZONE 'America/Los_Angeles'
            )
            GROUP BY user_id
        ) recent
        WHERE u.id = recent.user_id;
        """,
        """
        ALTER TABLE leaderboard.user_info
            DROP COLUMN daily_submission_count,
            DROP COLUMN submission_count_date;
        """,
    ),
]
