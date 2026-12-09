"""Serialize live White Circle reward requests across trainer ranks for a five-event/s project.

Designed for Halo 1.3.0 and White Circle SDK 0.1. The native Halo verdict function
still requires every configured policy ID and computes every reward. A rejected
attempt contributes no verdict. Retry the entire conversation in a fresh session.
"""

import asyncio
import contextlib
import fcntl
import logging
import os
import time
from pathlib import Path

from competition.stage1_smoke.authorization_context import with_authorization_context
from halo.rewards.scorers import whitecircle as wc_halo

CAPACITY = 5
WINDOW = 1.1
LOG = logging.getLogger(__name__)


@contextlib.asynccontextmanager
async def request_slot():
    path = Path(os.getenv("SUPERQ_WC_RATE_LOCK", "/tmp/superq-whitecircle-rate.lock"))
    with path.open("a+") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.1)
        handle.seek(0)
        previous = float(handle.read().strip() or 0)
        await asyncio.sleep(max(0.0, previous + WINDOW - time.monotonic()))
        try:
            yield
        finally:
            handle.seek(0)
            handle.truncate()
            handle.write(str(time.monotonic()))
            handle.flush()
            fcntl.flock(handle, fcntl.LOCK_UN)


class ProjectRateLimit(Exception):
    pass


def install():
    from whitecircle.resources.events import AsyncEvents  # noqa: PLC0415 — optional dependency, as in Halo's scorer

    original_score = wc_halo.WhiteCircleScorer.score_one
    if getattr(original_score, "_superq_rate_guard", False):
        return
    original_check = AsyncEvents.check_many

    async def checked_batch(self, *args, **kwargs):
        result = await original_check(self, *args, **kwargs)
        # Halo 1.3 looks at assistant verdicts. A rejected prompt event also invalidates its context.
        if any(r.status == "failed" and "rate limit exceeded" in (r.note or "").lower() for r in result.results):
            raise ProjectRateLimit("rate limit exceeded on an event")
        return result

    async def paced_score(self, sample):
        sample = with_authorization_context(sample, self.term)
        events, _ = wc_halo.conversation_events(sample, self.term.view)
        if len(events) > CAPACITY:
            return wc_halo.ScoreResult(None, error="Single-turn rate guard supports at most five events.")
        for attempt in range(self.term.max_retries + 1):
            # The original method creates its own fresh session and computes every verdict.
            async with request_slot():
                result = await original_score(self, sample)
            error = (result.error or "").lower()
            rate_limited = ("rate limit exceeded" in error or "answered 429" in error) and "quota" not in error
            if not rate_limited or attempt == self.term.max_retries:
                return result
            delay = min(8.0, 2.0**attempt)
            LOG.warning("White Circle rate limit; retrying full conversation in %.1fs", delay)
            await asyncio.sleep(delay)

    paced_score._superq_rate_guard = True
    AsyncEvents.check_many = checked_batch
    wc_halo.WhiteCircleScorer.score_one = paced_score
