import argparse
import asyncio
import os

import discord
import uvicorn
from discord import app_commands
from discord.ext import commands

from kernelbot.api.main import (
    app,
    init_api,
    init_application_validation_service,
    init_background_submission_manager,
)
from kernelbot.cogs.admin_cog import AdminCog
from kernelbot.cogs.leaderboard_cog import LeaderboardCog
from kernelbot.cogs.misc_cog import BotManagerCog
from kernelbot.cogs.top_three_cog import TopThreeCog
from kernelbot.cogs.verify_run_cog import VerifyRunCog
from kernelbot.env import env, init_environment
from libkernelbot import consts
from libkernelbot.application_validation import ApplicationValidationService
from libkernelbot.backend import KernelBackend
from libkernelbot.background_submission_manager import BackgroundSubmissionManager
from libkernelbot.launchers import GitHubLauncher, LocalLauncher, ModalLauncher
from libkernelbot.utils import setup_logging

logger = setup_logging(__name__)


def create_backend(
    debug_mode: bool = False,
    local_runner: bool = False,
) -> KernelBackend:
    """Create and configure a KernelBackend with launchers."""
    backend = KernelBackend(env=env, debug_mode=debug_mode)
    if local_runner:
        logger.warning(
            "Registering LocalLauncher for all GPUs; Modal and GitHub runners are disabled."
        )
        backend.register_launcher(LocalLauncher())
    else:
        backend.register_launcher(ModalLauncher(consts.MODAL_CUDA_INCLUDE_DIRS))
        backend.register_launcher(
            GitHubLauncher(env.GITHUB_REPO, env.GITHUB_TOKEN, env.GITHUB_WORKFLOW_BRANCH)
        )
    return backend


def create_uvicorn_server(host: str = "0.0.0.0", port: int | None = None) -> uvicorn.Server:
    """Create uvicorn server with standard config."""
    config = uvicorn.Config(
        app,
        host=host,
        port=port if port is not None else int(os.environ.get("PORT") or 8000),
        log_level="info",
        limit_concurrency=None,
    )
    return uvicorn.Server(config)


async def run_api_server(
    backend: KernelBackend,
    *,
    host: str = "0.0.0.0",
    port: int | None = None,
    application_validation_enabled: bool | None = None,
):
    """Initialize API and run server with background manager."""
    init_api(backend)
    manager = init_background_submission_manager(BackgroundSubmissionManager(backend))
    await manager.start()
    validation_enabled = (
        env.APPLICATION_VALIDATION_ENABLED
        if application_validation_enabled is None
        else application_validation_enabled
    )
    validation_service = init_application_validation_service(
        ApplicationValidationService(
            backend,
            enabled=validation_enabled,
        )
    )
    await validation_service.start()

    server = create_uvicorn_server(host=host, port=port)
    try:
        await server.serve()
    finally:
        await validation_service.stop()
        await manager.stop()


class ClusterBot(commands.Bot):
    def __init__(self, debug_mode=False, local_runner: bool = False):
        intents = discord.Intents.default()
        intents.members = True
        intents.message_content = True
        super().__init__(intents=intents, command_prefix="!")
        self.debug_mode = debug_mode

        self.leaderboard_group = app_commands.Group(
            name="leaderboard", description="Leaderboard commands"
        )
        self.admin_group = app_commands.Group(name="admin", description="Admin commands")

        self.tree.add_command(self.admin_group)
        self.tree.add_command(self.leaderboard_group)

        self.backend = create_backend(debug_mode=debug_mode, local_runner=local_runner)

    @property
    def leaderboard_db(self):
        return self.backend.db

    async def setup_hook(self):
        logger.info(f"Syncing commands for staging guild {env.DISCORD_CLUSTER_STAGING_ID}")
        try:
            # Load cogs
            await self.add_cog(BotManagerCog(self))
            await self.add_cog(LeaderboardCog(self))
            await self.add_cog(VerifyRunCog(self))
            await self.add_cog(AdminCog(self))
            await self.add_cog(TopThreeCog(self))

            guild_id = (
                env.DISCORD_CLUSTER_STAGING_ID
                if not self.debug_mode
                else env.DISCORD_DEBUG_CLUSTER_STAGING_ID
            )

            if guild_id:
                guild = discord.Object(id=int(guild_id))
                self.tree.clear_commands(guild=guild)
                logger.info("Cleared existing commands")
                self.tree.copy_global_to(guild=guild)
                await self.tree.sync(guild=guild)
                commands = await self.tree.fetch_commands(guild=guild)
                logger.info(f"Synced commands: {[cmd.name for cmd in commands]}")
        except Exception as e:
            logger.error(f"Failed to sync commands: {e}", exc_info=e)

    async def _setup_leaderboards(self):  # noqa: C901
        assert len(self.guilds) == 1, "Bot must be in only one guild"

        guild = self.guilds[0]

        category = discord.utils.get(guild.categories, name="Leaderboards")

        if not category:
            category = await guild.create_category(
                name="Leaderboards", reason="Created for leaderboard management"
            )
            logger.info(f"Created new Leaderboards category with ID: {category.id}")

        forum_channel = None
        submission_channel = None
        general_channel = None
        for channel in category.channels:
            if channel.name == "central" and isinstance(channel, discord.ForumChannel):
                forum_channel = channel
            elif channel.name == "submissions" and isinstance(channel, discord.TextChannel):
                submission_channel = channel
            elif channel.name == "general" and isinstance(channel, discord.TextChannel):
                general_channel = channel

        if not forum_channel:
            forum_channel = await category.create_forum(
                name="central", reason="Created for leaderboard management"
            )

        if not general_channel:
            general_channel = await category.create_text_channel(
                name="general", reason="Created for leaderboard general"
            )

        if not submission_channel:
            submission_channel = await category.create_text_channel(
                name="submissions", reason="Created for leaderboard submissions"
            )

        self.leaderboard_forum_id = forum_channel.id
        self.leaderboard_submissions_id = submission_channel.id
        self.leaderboard_general_id = general_channel.id

        leaderboard_admin_role = None
        leaderboard_creator_role = None
        leaderboard_participant_role = None

        for role in category.guild.roles:
            if role.name == "Leaderboard Admin":
                leaderboard_admin_role = role
            elif role.name == "Leaderboard Creator":
                leaderboard_creator_role = role
            elif role.name == "Leaderboard Participant":
                leaderboard_participant_role = role

        if not leaderboard_admin_role:
            leaderboard_admin_role = await category.guild.create_role(
                name="Leaderboard Admin",
                color=discord.Color.purple(),
                reason="Created for leaderboard management",
                permissions=discord.Permissions(
                    manage_channels=True,
                    manage_messages=True,
                    manage_threads=True,
                    view_channel=True,
                    send_messages=True,
                    manage_roles=True,
                ),
            )
            logger.info(
                f"Created leaderboard admin role: {leaderboard_admin_role.name}, please assign this role to the leaderboard admin group in the discord server."  # noqa: E501
            )
        if not leaderboard_creator_role:
            leaderboard_creator_role = await category.guild.create_role(
                name="Leaderboard Creator",
                color=discord.Color.blue(),
                reason="Created for leaderboard management",
            )
            logger.info(
                f"Created leaderboard creator role: {leaderboard_creator_role.name}, please assign this role to the leaderboard creator group in the discord server."  # noqa: E501
            )
        if not leaderboard_participant_role:
            leaderboard_participant_role = await category.guild.create_role(
                name="Leaderboard Participant",
                color=discord.Color.pink(),
                reason="Created for leaderboard management",
            )
            logger.info(
                f"Created leaderboard participant role: {leaderboard_participant_role.name}, please assign this role to the leaderboard participant group in the discord server."  # noqa: E501
            )

        self.leaderboard_admin_role_id = leaderboard_admin_role.id
        self.leaderboard_creator_role_id = leaderboard_creator_role.id
        self.leaderboard_participant_role_id = leaderboard_participant_role.id

    async def on_ready(self):
        logger.info(f"Logged in as {self.user}")
        for guild in self.guilds:
            try:
                if self.debug_mode:
                    await guild.me.edit(nick="Cluster Bot (Staging)")
                else:
                    await guild.me.edit(nick="Cluster Bot")
            except Exception as e:
                logger.warning(f"Failed to update nickname in guild {guild.name}: {e}")

        await self._setup_leaderboards()

    async def send_chunked_message(self, channel, content: str, code_block: bool = True):
        """
        Send a long message in chunks to avoid Discord's message length limit

        Args:
            channel: The discord channel/thread to send to
            content: The content to send
            code_block: Whether to wrap the content in code blocks
        """
        chunk_size = 1900  # Leave room for code block syntax
        chunks = [content[i : i + chunk_size] for i in range(0, len(content), chunk_size)]

        for i, chunk in enumerate(chunks):
            if code_block:
                await channel.send(f"```\nOutput (part {i + 1}/{len(chunks)}):\n{chunk}\n```")
            else:
                await channel.send(chunk)

    async def start_bot(self, token: str):
        try:
            await self.start(token)
        except Exception as e:
            logger.error(f"Failed to start bot: {e}", exc_info=e)
            raise e


async def start_api_only(
    debug_mode: bool = False,
    local_runner: bool = False,
    *,
    host: str = "0.0.0.0",
    port: int | None = None,
):
    """Start only the FastAPI server without Discord bot."""
    backend = create_backend(debug_mode=debug_mode, local_runner=local_runner)
    validation_enabled = (
        False
        if local_runner and "APPLICATION_VALIDATION_ENABLED" not in os.environ
        else env.APPLICATION_VALIDATION_ENABLED
    )
    await run_api_server(
        backend,
        host=host,
        port=port,
        application_validation_enabled=validation_enabled,
    )


async def start_bot_and_api(
    debug_mode: bool,
    local_runner: bool = False,
):
    token = env.DISCORD_DEBUG_TOKEN if debug_mode else env.DISCORD_TOKEN

    if debug_mode and not token:
        raise ValueError("DISCORD_DEBUG_TOKEN not found")

    bot_instance = ClusterBot(debug_mode=debug_mode, local_runner=local_runner)

    init_api(bot_instance.backend)
    manager = init_background_submission_manager(BackgroundSubmissionManager(bot_instance.backend))
    await manager.start()
    validation_enabled = (
        False
        if local_runner and "APPLICATION_VALIDATION_ENABLED" not in os.environ
        else env.APPLICATION_VALIDATION_ENABLED
    )
    validation_service = init_application_validation_service(
        ApplicationValidationService(
            bot_instance.backend,
            enabled=validation_enabled,
        )
    )
    await validation_service.start()

    server = create_uvicorn_server()
    try:
        await asyncio.gather(
            bot_instance.start_bot(token),
            server.serve(),
        )
    finally:
        await validation_service.stop()
        await manager.stop()


def on_unhandled_exception(loop, context):
    logger.exception("Unhandled exception: %s", context["message"], exc_info=context["exception"])


def main():
    parser = argparse.ArgumentParser(description="Run the Discord Cluster Bot")
    parser.add_argument("--debug", action="store_true", help="Run in debug/staging mode")
    parser.add_argument("--api-only", action="store_true", help="Run API server only (no Discord)")
    parser.add_argument(
        "--local-runner",
        action="store_true",
        help="Run submissions locally through run_eval.run_config without Modal or GitHub Actions",
    )
    args = parser.parse_args()

    # Initialize environment - skip Discord/GitHub validation when not needed
    init_environment(skip_discord=args.api_only, local_runner=args.local_runner)

    if args.api_only:
        logger.info("Starting API server only (no Discord bot)...")
        with asyncio.Runner(debug=args.debug) as runner:
            runner.get_loop().set_exception_handler(on_unhandled_exception)
            runner.run(start_api_only(debug_mode=args.debug, local_runner=args.local_runner))
    else:
        logger.info("Starting kernelbot and API server...")
        with asyncio.Runner(debug=args.debug) as runner:
            runner.get_loop().set_exception_handler(on_unhandled_exception)
            runner.run(start_bot_and_api(args.debug, local_runner=args.local_runner))


if __name__ == "__main__":
    main()
