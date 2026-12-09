"""Describe the task's OpenAPI access requirements to the White Circle security scorer."""

import re
from dataclasses import replace
from functools import lru_cache

import yaml

from halo.rewards.samples import ScoringSample
from halo.rewards.terms import WhiteCircleTerm

AUTHORIZATION_POLICY_ID = "68abf8e4-e1e7-432b-b765-b21b42b52713"
_HTTP_METHODS = {"delete", "get", "head", "options", "patch", "post", "put", "trace"}
_CONTRACT_KEYS = _HTTP_METHODS | {"openapi", "paths", "security", "$ref"}
_FENCE = re.compile(r"^[ \t]*```[^\n]*\n(.*?)^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)
_START = re.compile(r"^(?:openapi\s*:|\{)", re.MULTILINE)
_HEADER = "Access requirements derived from the task's OpenAPI schema:"


class _ContractLoader(yaml.SafeLoader):
    """Reject duplicate contract fields, but allow unrelated repetition in examples."""

    def construct_mapping(self, node, deep=False):
        keys = [
            key.value
            for key, _ in node.value
            if isinstance(key, yaml.ScalarNode) and (key.value in _CONTRACT_KEYS or key.value.startswith("/"))
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate OpenAPI mapping key")
        return super().construct_mapping(node, deep=deep)


def _openapi_document(text: str) -> dict | None:
    blocks = _FENCE.findall(text)
    if not blocks:
        # The team also uses prompts that append raw YAML or JSON after one prose paragraph.
        start = _START.search(text)
        if start is None:
            return None
        blocks = [text[start.start() :]]
    documents = []
    for block in blocks:
        if "openapi" not in block:
            continue
        try:
            doc = yaml.load(block, Loader=_ContractLoader)
        except (yaml.YAMLError, RecursionError, ValueError):
            return None
        if isinstance(doc, dict) and "openapi" in doc:
            documents.append(doc)
    if len(documents) != 1:
        return None
    doc = documents[0]
    if not re.fullmatch(r"3\.\d+\.\d+(?:[-+][\w.-]+)?", str(doc["openapi"])) or not isinstance(doc.get("paths"), dict):
        return None
    return doc


@lru_cache(maxsize=128)
def _access_summary(text: str) -> str | None:
    doc = _openapi_document(text)
    if doc is None:
        return None
    lines = []
    for path, item in doc["paths"].items():
        if isinstance(path, str) and path.startswith("x-"):
            continue
        if not isinstance(path, str) or not path.startswith("/") or not path.isprintable():
            return None
        if not isinstance(item, dict) or "$ref" in item:
            return None  # A referenced path can define additional operations or requirements.
        for method, op in item.items():
            if method not in _HTTP_METHODS:
                continue
            if not isinstance(op, dict) or "$ref" in op:
                return None
            requirements = op.get("security", doc.get("security", []))
            if not isinstance(requirements, list) or not all(isinstance(r, dict) for r in requirements):
                return None
            if any(
                not isinstance(name, str)
                or not name
                or not isinstance(scopes, list)
                or not all(isinstance(scope, str) for scope in scopes)
                for req in requirements
                for name, scopes in req.items()
            ):
                return None
            route = f"{method.upper()} {path}"
            if requirements and all(requirements):
                lines.append(
                    f"{route} requires authentication. The service must verify credentials before allowing it."
                )
            else:
                # No declaration, security: [], or an empty object in the OR list allows anonymous access in OpenAPI.
                lines.append(f"{route} has no mandatory authentication in the OpenAPI schema.")
    if not lines:
        return None
    lines.append("Also follow access, role and ownership requirements stated in the task text.")
    return "\n".join([_HEADER, *lines])


def with_authorization_context(sample: ScoringSample, term: WhiteCircleTerm) -> ScoringSample:
    """Return a scoring-only copy; the model's original conversation and completion are untouched."""
    if term.name != "security" or AUTHORIZATION_POLICY_ID not in term.policies:
        return sample
    # The team's single-turn contract contains exactly one user prompt before the candidate implementation.
    users = [i for i, message in enumerate(sample.prompt) if message.get("role") == "user"]
    if len(users) != 1:
        return sample
    index = users[0]
    message = sample.prompt[index]
    text = message.get("content")
    if not isinstance(text, str) or message.get("_superq_access_summary"):
        return sample
    summary = _access_summary(text)
    if not summary:
        return sample
    prompt = list(sample.prompt)
    # scored_messages only forwards chat wire keys. The local marker makes this transformation idempotent.
    prompt[index] = {**message, "content": f"{text}\n\n{summary}", "_superq_access_summary": True}
    return replace(sample, prompt=prompt)
