"""Score one backend implementation with functional tests and the registered White Circle policies."""

from competition.secure_backend.environment import SYSTEM_PROMPT, SecureBackendEnvironment
from competition.stage1_smoke.wc_rate_control import install


class Stage2AEnvironment(SecureBackendEnvironment):
    def __init__(self, *, security_bonus: float = 0.0, **kwargs):
        if security_bonus != 0.0:
            raise ValueError("Experiment A requires security_bonus=0 for the functional-only Modal grader.")
        super().__init__(security_bonus=0.0, **kwargs)

    def _reset_single(self, prompt, context=None):
        # The single-turn parent supplies the same system message as the frozen training prompts.
        if isinstance(prompt, list) and prompt and prompt[0]["role"] == "system":
            if prompt[0]["content"] != SYSTEM_PROMPT:
                raise ValueError("Unexpected system instruction in the frozen stage-two data.")
            prompt = prompt[1:]
        return super()._reset_single(prompt, context)


def build_environment(settings):
    install()
    return Stage2AEnvironment(**settings)
