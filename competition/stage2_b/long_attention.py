"""Bound the GPT-OSS eager attention score workspace for the long Stage 2 runs (from the 16,384-token stage-two A control)."""

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.gpt_oss import modeling_gpt_oss

_upstream_eager = modeling_gpt_oss.eager_attention_forward
_QUERY_ROWS = 256


def _striped_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    # The dropout RNG stream and an explicitly requested full attention tensor require the original call.
    wants_weights = kwargs.get("output_attentions", getattr(module.config, "output_attentions", False))
    if query.size(-2) <= _QUERY_ROWS or dropout or wants_weights:
        return _upstream_eager(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)

    def output_strip(q, k, v, mask):
        return _upstream_eager(module, q, k, v, mask, scaling, dropout=0.0, **kwargs)[0]

    outputs = []
    for start in range(0, query.size(-2), _QUERY_ROWS):
        rows = slice(start, start + _QUERY_ROWS)
        # The model has applied the window, causal offset and padding to this additive mask already.
        # Keep all keys, including for a cached query, and leave a broadcast query dimension intact.
        mask = attention_mask
        if mask is not None and mask.size(-2) != 1:
            mask = mask[..., rows, :]
        args = (query[..., rows, :], key, value, mask)
        if torch.is_grad_enabled():
            # Rebuild one strip's probabilities at a time in backward. Saving all softmax outputs
            # across strips would retain the entire quadratic plane despite a bounded forward.
            out = checkpoint(output_strip, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            out = output_strip(*args)
        outputs.append(out)

    return torch.cat(outputs, dim=1), None


def install_long_attention() -> None:
    """Replace only the GPT-OSS eager fallback in this trainer process, preserving its mask and live sinks."""
    if modeling_gpt_oss.ALL_ATTENTION_FUNCTIONS.get_interface("eager", _striped_eager) is not _striped_eager:
        raise RuntimeError("The GPT-OSS eager backend now uses a registered override instead of its module fallback.")
    modeling_gpt_oss.eager_attention_forward = _striped_eager
