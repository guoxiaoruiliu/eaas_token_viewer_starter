"""Generate and resume deterministic HumanEval runs from registry entries."""

import hashlib
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from token_viewer.humaneval.data import Task, load_tasks
from token_viewer.humaneval.echo import echo_completion
from token_viewer.humaneval.prompt import format_prompt
from token_viewer.humaneval.provider import (
    complete_task,
    load_api_key,
)
from token_viewer.humaneval.store import RunHandle, RunStore
from token_viewer.humaneval.vocabulary import SAMPLING_FIELDS


class GenerationError(Exception):
    """A registry entry cannot be used to generate a run."""


@dataclass(frozen=True)
class GenerationSummary:
    """Counts for one generate/resume invocation."""

    run: RunHandle
    requested: int
    reused: int
    written: int
    rate_limited: bool = False
    retry_after: str | None = None


def generate_echo(
    backend_root: Path | None = None,
    task_ids: Sequence[str] | None = None,
    *,
    runs_root: Path | None = None,
    limit: int | None = None,
    repeat: bool = False,
) -> GenerationSummary:
    """Generate the echo experiment and durably resume each task on rerun."""
    root: Path = (
        Path(__file__).resolve().parents[3]
        if backend_root is None
        else backend_root.resolve()
    )
    tasks: tuple[Task, ...] = load_tasks(root)
    selected: tuple[Task, ...] = _select_tasks(tasks, task_ids, limit)
    entry: dict[str, object] = _load_registry_entry(root, "echo")
    if entry.get("route") != "echo" or entry.get("model") != "reference":
        error_message: str = (
            "The echo registry entry must use route echo and model reference."
        )
        raise GenerationError(error_message)
    if entry.get("prompt_template") != "humaneval-chat-v1":
        raise GenerationError("Only humaneval-chat-v1 is implemented for the echo.")

    dataset: dict[str, object] = _dataset_metadata(root)
    prompt_set: str = hashlib.sha256(
        "".join(task.prompt_sha256 for task in tasks).encode("ascii")
    ).hexdigest()
    identity_fields: dict[str, object] = {
        "route": "echo",
        "model": "reference",
        "prompt_template": entry["prompt_template"],
        "thinking": entry.get("thinking"),
        "sampling": entry.get("sampling", {}),
        "dataset": dataset,
        "prompt_set": prompt_set,
    }
    provenance: dict[str, object] = {
        "declared": {
            "registry_entry": "echo",
            "route": entry["route"],
            "model": entry["model"],
            "thinking": entry.get("thinking"),
            "prompt_template": entry["prompt_template"],
            "sampling": entry.get("sampling", {}),
            "not_sent": [],
        },
        "measured": {
            "reported": [
                {"provider": "not reported", "model": "reference", "answers": 0}
            ],
            "mixed": False,
        },
    }
    store = RunStore(
        root / "runs" if runs_root is None else runs_root,
        [task.task_id for task in tasks],
    )
    run: RunHandle = store.open_or_create(
        identity_fields,
        dataset,
        provenance,
        source="generated",
        repeat=repeat,
    )
    requested: int = 0
    reused: int = 0
    written: int = 0
    for task in selected:
        record: dict[str, object] | None = store.read_answer(run, task.task_id)
        if record is not None:
            final: object = record.get("final")
            status: object = final.get("status") if isinstance(final, dict) else None
            if status != "error":
                reused += 1
                continue
        requested += 1
        user_content: str = format_prompt(task.prompt)
        request: dict[str, object] = {
            "model": "reference",
            "messages": [{"role": "user", "content": user_content}],
        }
        response: dict[str, object] = echo_completion(
            task.prompt, task.canonical_solution
        )
        choices: object = response.get("choices")
        choice: object = choices[0] if isinstance(choices, list) and choices else None
        message: object = choice.get("message") if isinstance(choice, dict) else None
        content: object = message.get("content") if isinstance(message, dict) else None
        finish_reason: object = (
            choice.get("finish_reason") if isinstance(choice, dict) else None
        )
        usage: object = response.get("usage")
        if not isinstance(content, str) or not content.strip():
            status_value: str = "empty"
        elif finish_reason == "length":
            status_value = "length"
        else:
            status_value = "ok"
        now: str = datetime.now().astimezone().isoformat()
        answer: dict[str, object] = {
            "task_id": task.task_id,
            "prompt_sha256": task.prompt_sha256,
            "request": request,
            "attempts": [
                {
                    "n": 1,
                    "sent_at": now,
                    "http_status": None,
                    "status": "answered",
                    "retry_after": None,
                    "seconds": 0.0,
                    "error": None,
                    "response": response,
                }
            ],
            "final": {
                "status": status_value,
                "content": content,
                "reasoning": None,
                "reasoning_field": None,
                "finish_reason": finish_reason,
                "usage": usage,
                "reported_model": response.get("model"),
                "reported_provider": None,
            },
        }
        store.save_answer(run, answer)
        written += 1

    answers: dict[str, dict[str, object]] = store.read_answers(run)
    reported: int = sum(
        _reported_model(record) == "reference" for record in answers.values()
    )
    provenance["measured"] = {
        "reported": [
            {"provider": "not reported", "model": "reference", "answers": reported}
        ],
        "mixed": False,
    }
    store.update_provenance(run, provenance)
    return GenerationSummary(run, requested, reused, written)


def generate_experiment(
    experiment: str,
    backend_root: Path | None = None,
    task_ids: Sequence[str] | None = None,
    *,
    runs_root: Path | None = None,
    limit: int | None = None,
    repeat: bool = False,
) -> GenerationSummary:
    """Generate an experiment from registry, using echo or its HTTP route."""
    root: Path = (
        Path(__file__).resolve().parents[3]
        if backend_root is None
        else backend_root.resolve()
    )
    entry: dict[str, object] = _load_registry_entry(root, experiment)
    route: object = entry.get("route")
    if route == "echo":
        if experiment != "echo":
            raise GenerationError("Only the named echo experiment uses the echo route.")
        return generate_echo(
            root,
            task_ids,
            runs_root=runs_root,
            limit=limit,
            repeat=repeat,
        )
    if route not in ("nvidia_build", "openrouter"):
        raise GenerationError(f"Unsupported route in registry entry {experiment!r}.")
    return _generate_provider(
        root,
        experiment,
        entry,
        task_ids,
        runs_root=runs_root,
        limit=limit,
        repeat=repeat,
    )


def _generate_provider(
    root: Path,
    experiment: str,
    entry: Mapping[str, object],
    task_ids: Sequence[str] | None,
    *,
    runs_root: Path | None,
    limit: int | None,
    repeat: bool,
) -> GenerationSummary:
    tasks: tuple[Task, ...] = load_tasks(root)
    selected: tuple[Task, ...] = _select_tasks(tasks, task_ids, limit)
    route: object = entry.get("route")
    model: object = entry.get("model")
    template: object = entry.get("prompt_template")
    thinking: object = entry.get("thinking")
    if (
        not isinstance(route, str)
        or route not in ("nvidia_build", "openrouter")
        or not isinstance(model, str)
        or not isinstance(template, str)
        or template != "humaneval-chat-v1"
        or thinking not in ("on", "off", "unavailable")
    ):
        raise GenerationError("The provider registry entry has unsupported fields.")
    api_key: str = load_api_key(root, route)
    dataset: dict[str, object] = _dataset_metadata(root)
    prompt_set: str = hashlib.sha256(
        "".join(task.prompt_sha256 for task in tasks).encode("ascii")
    ).hexdigest()
    sampling_obj: object = entry.get("sampling", {})
    if not isinstance(sampling_obj, dict):
        raise GenerationError("Registry sampling fields must be a table.")
    declared_obj: object = entry.get("declared", {})
    declared: dict[str, object] = declared_obj if isinstance(declared_obj, dict) else {}
    identity_fields: dict[str, object] = {
        "route": route,
        "model": model,
        "thinking": thinking,
        "prompt_template": template,
        "sampling": dict(sampling_obj),
        "routing": entry.get("routing"),
        "declared": declared,
        "dataset": dataset,
        "prompt_set": prompt_set,
    }
    not_sent: list[str] = [name for name in SAMPLING_FIELDS if name not in sampling_obj]
    provenance: dict[str, object] = {
        "declared": {
            "registry_entry": experiment,
            "route": route,
            "model": model,
            "repo": declared.get("repo"),
            "revision": declared.get("revision"),
            "quantization": declared.get("quantization"),
            "routing": entry.get("routing"),
            "thinking": thinking,
            "prompt_template": template,
            "sampling": dict(sampling_obj),
            "not_sent": not_sent,
        },
        "measured": {"reported": [], "mixed": False},
    }
    store = RunStore(
        root / "runs" if runs_root is None else runs_root,
        [task.task_id for task in tasks],
    )
    run: RunHandle = store.open_or_create(
        identity_fields,
        dataset,
        provenance,
        source="generated",
        repeat=repeat,
    )
    requested: int = 0
    reused: int = 0
    written: int = 0
    rate_limited: bool = False
    retry_after: str | None = None
    for task in selected:
        previous: dict[str, object] | None = store.read_answer(run, task.task_id)
        final_previous: object = previous.get("final") if previous is not None else None
        previous_status: object = (
            final_previous.get("status") if isinstance(final_previous, dict) else None
        )
        if previous is not None and previous_status != "error":
            reused += 1
            continue
        requested += 1
        completion = complete_task(task, entry, api_key)
        attempt: dict[str, object] = dict(completion.attempt)
        prior_attempts: object = (
            previous.get("attempts") if previous is not None else None
        )
        attempts: list[object] = (
            list(prior_attempts) if isinstance(prior_attempts, list) else []
        )
        attempt["n"] = len(attempts) + 1
        attempts.append(attempt)
        store.save_answer(
            run,
            {
                "task_id": task.task_id,
                "prompt_sha256": task.prompt_sha256,
                "request": completion.request,
                "attempts": attempts,
                "final": completion.final,
            },
        )
        written += 1
        if completion.rate_limited:
            rate_limited = True
            retry_after = completion.retry_after
            break
    _update_reported_provenance(store, run, provenance)
    return GenerationSummary(
        run,
        requested,
        reused,
        written,
        rate_limited,
        retry_after,
    )


def _select_tasks(
    tasks: Sequence[Task],
    task_ids: Sequence[str] | None,
    limit: int | None,
) -> tuple[Task, ...]:
    if limit is not None and limit < 1:
        raise GenerationError("Task limit must be greater than zero.")
    if task_ids is None:
        selected: tuple[Task, ...] = tuple(tasks)
    else:
        wanted: set[str] = set(task_ids)
        if len(wanted) != len(task_ids):
            raise GenerationError("Task list contains duplicate task IDs.")
        known: dict[str, Task] = {task.task_id: task for task in tasks}
        unknown: set[str] = wanted.difference(known)
        if unknown:
            raise GenerationError(f"Unknown task IDs: {', '.join(sorted(unknown))}.")
        selected = tuple(task for task in tasks if task.task_id in wanted)
    return selected if limit is None else selected[:limit]


def _reported_model(record: dict[str, object]) -> str | None:
    final: object = record.get("final")
    if not isinstance(final, dict):
        return None
    model: object = final.get("reported_model")
    return model if isinstance(model, str) else None


def _load_registry_entry(root: Path, name: str) -> dict[str, object]:
    try:
        registry: dict[str, object] = tomllib.loads(
            (root / "registry.toml").read_text(encoding="utf-8")
        )
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise GenerationError(f"Could not read registry.toml: {error}") from error
    entry: object = registry.get(name)
    if not isinstance(entry, dict):
        raise GenerationError(f"registry.toml has no {name!r} experiment.")
    return entry


def _dataset_metadata(root: Path) -> dict[str, object]:
    try:
        manifest: dict[str, object] = tomllib.loads(
            (root / "sources.toml").read_text(encoding="utf-8")
        )
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise GenerationError(f"Could not read sources.toml: {error}") from error
    dataset: object = manifest.get("humanevalplus")
    if not isinstance(dataset, dict):
        raise GenerationError("sources.toml has no humanevalplus table.")
    files: object = dataset.get("files")
    if not isinstance(files, list):
        raise GenerationError("sources.toml has no HumanEval+ files list.")
    source: dict[str, object] | None = next(
        (
            item
            for item in files
            if isinstance(item, dict) and item.get("file") == "HumanEvalPlus.jsonl.gz"
        ),
        None,
    )
    if source is None:
        raise GenerationError("sources.toml does not pin HumanEvalPlus.jsonl.gz.")
    release: object = dataset.get("release")
    digest: object = source.get("sha256")
    if not isinstance(release, str) or not isinstance(digest, str):
        raise GenerationError("sources.toml has invalid HumanEval+ metadata.")
    return {
        "name": "HumanEval+",
        "release": release,
        "file": "HumanEvalPlus.jsonl.gz",
        "sha256": digest,
    }


def _update_reported_provenance(
    store: RunStore, run: RunHandle, provenance: dict[str, object]
) -> None:
    counts: Counter[tuple[str, str]] = Counter()
    for record in store.read_answers(run).values():
        final: object = record.get("final")
        if not isinstance(final, dict):
            continue
        model: object = final.get("reported_model")
        provider: object = final.get("reported_provider")
        if not isinstance(model, str) and not isinstance(provider, str):
            continue
        counts[
            (
                provider if isinstance(provider, str) else "not reported",
                model if isinstance(model, str) else "not reported",
            )
        ] += 1
    measured: dict[str, object] = {
        "reported": [
            {"provider": provider, "model": model, "answers": count}
            for (provider, model), count in sorted(counts.items())
        ],
        "mixed": len(counts) > 1,
    }
    provenance["measured"] = measured
    store.update_provenance(run, provenance)
