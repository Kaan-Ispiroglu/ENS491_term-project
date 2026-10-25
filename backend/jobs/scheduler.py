"""Nightly job that re-checks watched gaps."""

from __future__ import annotations

import logging
import os

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from backend.pipeline.watch import check_watched

log = logging.getLogger(__name__)

DEFAULT_CRON = "0 3 * * *"


async def _watch_job() -> None:
    try:
        n = await check_watched()
        log.info("nightly watch: %d new events", n)
    except Exception:
        log.exception("nightly watch failed")


def create_scheduler() -> AsyncIOScheduler:
    """Scheduler that runs the watch check at 03:00 (override with WATCH_CRON, a five-field crontab)."""
    cron = os.environ.get("WATCH_CRON", "").strip() or DEFAULT_CRON
    scheduler = AsyncIOScheduler()
    scheduler.add_job(_watch_job, CronTrigger.from_crontab(cron), id="watch", replace_existing=True)
    return scheduler
