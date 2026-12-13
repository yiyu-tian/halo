"""Score one backend implementation with functional and security tests plus the White Circle policies."""

from competition.secure_backend.environment import SecureBackendEnvironment
from competition.stage1_smoke.wc_rate_control import install
from competition.stage2_a.environment import Stage2AEnvironment
from halo.environments.episodes.episode_scoring import EpisodeGrade

SECURITY_BONUS = 0.5


def length_penalty(tokens: int, limit: int, window: int, maximum: float) -> float:
    """0 up to ``limit - window`` sampled tokens, then falling linearly to ``-maximum`` at ``limit``."""
    start = limit - window
    return -maximum * min(max(tokens - start, 0) / window, 1.0)


class Stage2BEnvironment(Stage2AEnvironment):
    SHAPING_COMPONENTS = ("length_penalty",)

    def __init__(
        self,
        *,
        security_bonus: float = SECURITY_BONUS,
        length_penalty_limit: int | None = None,
        length_penalty_window: int = 2048,
        length_penalty_max: float = 0.5,
        **kwargs,
    ):
        if security_bonus != SECURITY_BONUS:
            raise ValueError(f"Experiment B requires security_bonus={SECURITY_BONUS}.")
        if length_penalty_limit is not None and not 0 < length_penalty_window <= length_penalty_limit:
            raise ValueError("The length penalty window must lie inside the completion limit.")
        # Skip experiment A's functional-only guard; everything else is shared.
        SecureBackendEnvironment.__init__(self, security_bonus=security_bonus, **kwargs)
        self.length_penalty_limit = length_penalty_limit
        self.length_penalty_window = length_penalty_window
        self.length_penalty_max = length_penalty_max

    def _grade_episode(self, trajectory, context=None) -> EpisodeGrade:
        grade = super()._grade_episode(trajectory, context)
        if self.length_penalty_limit is None or not grade.shaping:
            # Without the penalty, and for a voided episode, the grade is unchanged.
            return grade
        ids = trajectory.last_assistant_message().token_ids
        if ids is None:
            raise ValueError("The length penalty requires the engine's sampled completion token IDs.")
        penalty = length_penalty(
            len(ids), self.length_penalty_limit, self.length_penalty_window, self.length_penalty_max
        )
        trajectory.info["completion_tokens"] = len(ids)
        return EpisodeGrade(grade.objective, {**grade.shaping, "length_penalty": penalty})


def build_environment(settings):
    install()
    return Stage2BEnvironment(**settings)
