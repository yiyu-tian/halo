"""Score one backend implementation with functional and security tests plus the White Circle policies."""

from competition.secure_backend.environment import SecureBackendEnvironment
from competition.stage1_smoke.wc_rate_control import install
from competition.stage2_a.environment import Stage2AEnvironment

SECURITY_BONUS = 0.5


class Stage2BEnvironment(Stage2AEnvironment):
    def __init__(self, *, security_bonus: float = SECURITY_BONUS, **kwargs):
        if security_bonus != SECURITY_BONUS:
            raise ValueError(f"Experiment B requires security_bonus={SECURITY_BONUS}.")
        # Skip experiment A's functional-only guard; everything else is shared.
        SecureBackendEnvironment.__init__(self, security_bonus=security_bonus, **kwargs)


def build_environment(settings):
    install()
    return Stage2BEnvironment(**settings)
