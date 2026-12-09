"""The versioned, shared chat prompt used by HumanEval generation routes."""

_INSTRUCTION: str = (
    "Complete the following Python function. Reply with the complete function "
    "in one Python code block."
)


def format_prompt(prompt: str) -> str:
    """Wrap one HumanEval task in the shared chat instruction."""
    return f"{_INSTRUCTION}\n\n```python\n{prompt}```"
