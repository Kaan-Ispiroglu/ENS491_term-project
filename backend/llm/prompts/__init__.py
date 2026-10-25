"""Prompt helpers. Every system message starts with 'TASK: <name>' so logs,
the response cache and the test fakes can tell calls apart."""


def system(task: str, body: str) -> str:
    return f"TASK: {task}\n\n{body.strip()}\n\nAnswer with JSON only, matching the given schema."
