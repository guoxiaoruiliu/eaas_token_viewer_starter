"""Build the comparison view-model from the local run and verdict store."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TypeGuard
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from token_viewer.humaneval.controller import CommandError, ComparisonController
from token_viewer.humaneval.data import Task, load_tasks
from token_viewer.humaneval.extract import extract_code
from token_viewer.humaneval.store import RunHandle, RunStore, StoreError
from token_viewer.humaneval.view_models import (
    CheckResult,
    ComparisonViewModel,
    ExperimentOption,
    InputView,
    MessageView,
    OutputView,
    Provenance,
    ReportedCount,
    RunOption,
    Score,
    SentField,
    SideView,
    StoreView,
    TaskDetail,
    TaskRow,
    TaskSide,
    VerdictCell,
    VerdictView,
)
from token_viewer.humaneval.vocabulary import (
    OWNER,
    SAMPLING_FIELDS,
    AnswerStatus,
    Cause,
    Oracle,
    Presence,
    RunState,
    Side,
    Thinking,
    VerdictStatus,
)

_ORACLES: tuple[Oracle, Oracle] = ("base", "plus")
_ANSWER_STATUSES: tuple[AnswerStatus, ...] = (
    "ok",
    "length",
    "empty",
    "error",
    "missing",
)
_VERDICT_STATUSES: tuple[VerdictStatus, ...] = (
    "passed",
    "failed",
    "excluded",
    "not_graded",
)
_CAUSES: frozenset[str] = frozenset(OWNER)


@dataclass
class _StoredRun:
    """The selected local run and its durable records."""

    handle: RunHandle
    manifest: dict[str, object]
    answers: dict[str, dict[str, object]]
    verdicts: dict[Oracle, dict[str, dict[str, object]]] = field(default_factory=dict)
    verdict_identities: dict[Oracle, str] = field(default_factory=dict)


class StoreComparisonController(ComparisonController):
    """Read-only comparison controller; generation and grading stay in CLI."""

    def __init__(
        self, backend_root: Path | None = None, runs_root: Path | None = None
    ) -> None:
        """Set the local storage locations without opening provider clients."""
        self.backend_root: Path = (
            Path(__file__).resolve().parents[3]
            if backend_root is None
            else backend_root.resolve()
        )
        self.runs_root: Path = (
            self.backend_root / "runs" if runs_root is None else runs_root.resolve()
        )
        self._selected_experiment: dict[Side, str | None] = {
            "left": None,
            "right": None,
        }
        self._selected_run: dict[Side, str | None] = {"left": None, "right": None}
        self._selected_task: str | None = None
        self._checks: dict[str, CheckResult] = {}

    def view_model(self) -> ComparisonViewModel:
        """Reload the store and return a comparison of the selected runs."""
        tasks: tuple[Task, ...] = load_tasks(self.backend_root)
        store: RunStore = RunStore(
            self.runs_root, tuple(task.task_id for task in tasks)
        )
        runs: list[_StoredRun] = self._load_runs(store)
        groups: dict[str, list[_StoredRun]] = self._group_runs(runs)
        self._select_defaults(groups)
        experiments: list[ExperimentOption] = [
            self._experiment_option(key, group)
            for key, group in sorted(
                groups.items(), key=lambda item: self._experiment_name(item[1][0])
            )
        ]
        left_run: _StoredRun | None = self._selected_stored_run("left", groups)
        right_run: _StoredRun | None = self._selected_stored_run("right", groups)
        left: SideView = self._side_view("left", left_run, groups, right_run, tasks)
        right: SideView = self._side_view("right", right_run, groups, left_run, tasks)
        rows: list[TaskRow] = [
            self._task_row(task, left_run, right_run) for task in tasks
        ]
        comparable: bool = (
            left_run is not None
            and right_run is not None
            and self._dataset_hash(left_run) == self._dataset_hash(right_run)
        )
        comparison_note: str | None = None
        if not comparable:
            comparison_note = "The selected runs do not have the same dataset."
        elif (
            left_run is not None
            and right_run is not None
            and (
                not self._prompts_known(left_run) or not self._prompts_known(right_run)
            )
        ):
            comparison_note = (
                "The imported archive did not record its prompts; task pairing "
                "uses the pinned dataset."
            )
        detail: TaskDetail | None = None
        if self._selected_task is not None:
            selected: Task | None = next(
                (task for task in tasks if task.task_id == self._selected_task), None
            )
            if selected is not None:
                detail = self._task_detail(selected, left_run, right_run, tasks)
        notice: str | None = None
        if not runs:
            notice = "No runs are stored. Start with `uv run humaneval generate echo`."
        return ComparisonViewModel(
            title="HumanEval+ comparison",
            notice=notice,
            store=StoreView(
                path=str(self.runs_root),
                read_at=datetime.now().astimezone().isoformat(),
            ),
            experiments=experiments,
            left=left,
            right=right,
            comparable=comparable,
            comparison_note=comparison_note,
            tasks=rows,
            task=detail,
        )

    def select_experiment(self, side: Side, key: str) -> ComparisonViewModel:
        """Select an experiment and its most recently stored run."""
        groups: dict[str, list[_StoredRun]] = self._current_groups()
        if key not in groups:
            raise CommandError(f"No experiment has key {key!r}.")
        self._selected_experiment[side] = key
        self._selected_run[side] = self._latest_run(groups[key]).handle.run_id
        return self.view_model()

    def select_run(self, side: Side, key: str) -> ComparisonViewModel:
        """Select a run that belongs to the side's chosen experiment."""
        groups: dict[str, list[_StoredRun]] = self._current_groups()
        experiment: str | None = self._selected_experiment[side]
        if experiment is None or experiment not in groups:
            raise CommandError("Choose an experiment before choosing a run.")
        if not any(run.handle.run_id == key for run in groups[experiment]):
            message: str = f"Run {key!r} does not belong to experiment {experiment!r}."
            raise CommandError(message)
        self._selected_run[side] = key
        return self.view_model()

    def select_task(self, task_id: str) -> ComparisonViewModel:
        """Select a known HumanEval+ task for the detailed comparison."""
        tasks: tuple[Task, ...] = load_tasks(self.backend_root)
        if not any(task.task_id == task_id for task in tasks):
            raise CommandError(f"Unknown HumanEval+ task {task_id!r}.")
        self._selected_task = task_id
        return self.view_model()

    def check(self, side: Side) -> ComparisonViewModel:
        """Check the selected run's declaration against public Hub metadata."""
        groups: dict[str, list[_StoredRun]] = self._current_groups()
        self._select_defaults(groups)
        run: _StoredRun | None = self._selected_stored_run(side, groups)
        if run is None:
            raise CommandError("Choose a stored experiment before checking it.")

        provenance: dict[str, object] = self._mapping(
            run.manifest.get("provenance"), "provenance"
        )
        declared: dict[str, object] = self._mapping(
            provenance.get("declared"), "declared"
        )
        repo: str | None = self._optional_string(declared.get("repo"))
        revision: str | None = self._optional_string(declared.get("revision"))
        current_commit: str | None = (
            None if repo is None else self._latest_hf_commit(repo)
        )
        weights_same: bool | None = (
            True if revision is not None and current_commit == revision else None
        )
        if repo is None:
            note = "No Hugging Face repository was declared; no remote lookup was made."
        elif revision is None:
            note = (
                "The current default-branch commit was checked, but no declared "
                "revision is available for comparison."
            )
        elif weights_same:
            note = (
                "The declared revision is the current repository commit. "
                "The files are at the same commit; model weights were not downloaded."
            )
        else:
            note = (
                "The declared revision differs from the current repository commit. "
                "Weight-file hashes were not downloaded or compared."
            )

        registry_entry: str | None = self._optional_string(
            declared.get("registry_entry")
        )
        source: object = run.manifest.get("source")
        command = (
            f"uv run humaneval generate {registry_entry}"
            if registry_entry is not None
            else (
                "This run was imported; generate it from its original source."
                if source == "imported"
                else "No generation command was recorded for this run."
            )
        )
        answered: int = self._answered_count(run)
        total: int = self._total(run)
        run_state: Presence = (
            "complete" if answered == total else "partial" if answered else "missing"
        )
        self._checks[run.handle.identity_hash] = CheckResult(
            checked_at=datetime.now().astimezone().isoformat(),
            declared_revision=revision,
            current_commit=current_commit,
            weights_same=weights_same,
            run_state=run_state,
            command=command,
            note=note,
        )
        return self.view_model()

    @staticmethod
    def _latest_hf_commit(repo: str) -> str:
        """Resolve a public model repository's current default-branch commit."""
        encoded_repo: str = quote(repo, safe="/")
        request = Request(
            f"https://huggingface.co/api/models/{encoded_repo}",
            headers={
                "Accept": "application/json",
                "User-Agent": "eaas-token-viewer/0.1",
            },
        )
        try:
            with urlopen(request, timeout=10) as response:  # noqa: S310  # fixed HTTPS Hugging Face API endpoint
                body: object = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise CommandError(
                f"Hugging Face returned HTTP {error.code} while checking {repo!r}."
            ) from error
        except (
            URLError,
            TimeoutError,
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as error:
            raise CommandError(
                f"Could not check Hugging Face repository {repo!r}: {error}"
            ) from error
        sha: object = body.get("sha") if isinstance(body, dict) else None
        if not isinstance(sha, str):
            raise CommandError(
                f"Hugging Face returned no current commit for repository {repo!r}."
            )
        return sha

    def _current_groups(self) -> dict[str, list[_StoredRun]]:
        tasks: tuple[Task, ...] = load_tasks(self.backend_root)
        store: RunStore = RunStore(
            self.runs_root, tuple(task.task_id for task in tasks)
        )
        return self._group_runs(self._load_runs(store))

    def _load_runs(self, store: RunStore) -> list[_StoredRun]:
        if not self.runs_root.exists():
            return []
        found: list[_StoredRun] = []
        for manifest_path in self.runs_root.glob("*/*/run.json"):
            manifest: dict[str, object] = store.read_run(
                RunHandle(
                    manifest_path.parent,
                    self._manifest_run_id(manifest_path),
                    self._manifest_identity(manifest_path),
                )
            )
            identity: object = manifest.get("generation_identity")
            if not isinstance(identity, dict):
                raise StoreError(f"{manifest_path} has no generation identity.")
            identity_hash: object = identity.get("hash")
            fields: object = identity.get("fields")
            if (
                not isinstance(identity_hash, str)
                or not isinstance(fields, dict)
                or identity_hash != self._manifest_identity(manifest_path)
            ):
                raise StoreError(f"{manifest_path} has an invalid generation identity.")
            handle: RunHandle = RunHandle(
                manifest_path.parent,
                self._manifest_run_id(manifest_path),
                identity_hash,
            )
            answers: dict[str, dict[str, object]] = store.read_answers(handle)
            item: _StoredRun = _StoredRun(handle, manifest, answers)
            verdict_root: Path = handle.path / "verdicts"
            if verdict_root.exists():
                for directory in verdict_root.iterdir():
                    metadata_path: Path = directory / "verdict.json"
                    if not metadata_path.is_file():
                        continue
                    metadata: dict[str, object] = self._read_object(metadata_path)
                    verdict_fields: object = metadata.get("fields")
                    digest: object = metadata.get("hash")
                    if not isinstance(verdict_fields, dict) or not isinstance(
                        digest, str
                    ):
                        raise StoreError(f"{metadata_path} has no identity.")
                    oracle: object = verdict_fields.get("oracle")
                    if oracle not in _ORACLES:
                        continue
                    typed_oracle: Oracle = oracle
                    item.verdicts[typed_oracle] = store.read_verdicts(
                        handle, verdict_fields
                    )
                    item.verdict_identities[typed_oracle] = digest
            found.append(item)
        return sorted(found, key=lambda run: self._created(run))

    def _group_runs(self, runs: Sequence[_StoredRun]) -> dict[str, list[_StoredRun]]:
        groups: dict[str, list[_StoredRun]] = {}
        full_hashes: dict[str, str] = {}
        for run in runs:
            short: str = run.handle.identity_hash[:12]
            previous: str | None = full_hashes.get(short)
            if previous is not None and previous != run.handle.identity_hash:
                raise StoreError(f"Generation identity prefix collision: {short}.")
            full_hashes[short] = run.handle.identity_hash
            groups.setdefault(short, []).append(run)
        return groups

    def _select_defaults(self, groups: Mapping[str, list[_StoredRun]]) -> None:
        if not groups:
            return
        keys: list[str] = sorted(
            groups, key=lambda key: self._experiment_name(groups[key][0])
        )
        imported: list[str] = [
            key
            for key in keys
            if any(run.manifest.get("source") == "imported" for run in groups[key])
        ]
        generated: list[str] = [
            key
            for key in keys
            if any(run.manifest.get("source") == "generated" for run in groups[key])
        ]
        defaults: dict[Side, str] = {
            "left": generated[0] if generated else keys[0],
            "right": (
                imported[0] if imported else keys[1] if len(keys) > 1 else keys[0]
            ),
        }
        for side in ("left", "right"):
            selected: str | None = self._selected_experiment[side]
            if selected not in groups:
                self._selected_experiment[side] = defaults[side]
                self._selected_run[side] = self._latest_run(
                    groups[defaults[side]]
                ).handle.run_id
            selected_run: str | None = self._selected_run[side]
            if not any(
                run.handle.run_id == selected_run
                for run in groups[self._selected_experiment[side] or defaults[side]]
            ):
                selected_group: str = self._selected_experiment[side] or defaults[side]
                self._selected_run[side] = self._latest_run(
                    groups[selected_group]
                ).handle.run_id

    def _selected_stored_run(
        self, side: Side, groups: Mapping[str, list[_StoredRun]]
    ) -> _StoredRun | None:
        experiment: str | None = self._selected_experiment[side]
        selected: str | None = self._selected_run[side]
        if experiment is None or selected is None or experiment not in groups:
            return None
        return next(
            (run for run in groups[experiment] if run.handle.run_id == selected),
            None,
        )

    def _side_view(
        self,
        side: Side,
        run: _StoredRun | None,
        groups: Mapping[str, list[_StoredRun]],
        other: _StoredRun | None,
        tasks: Sequence[Task],
    ) -> SideView:
        key: str | None = self._selected_experiment[side]
        group: list[_StoredRun] = [] if key is None else groups.get(key, [])
        runs: list[RunOption] = [self._run_option(item) for item in group]
        scores: list[Score] = (
            [] if run is None or other is None else self._scores(run, other, tasks)
        )
        return SideView(
            side=side,
            experiment=key,
            run=None if run is None else run.handle.run_id,
            runs=runs,
            provenance=None if run is None else self._provenance(run, group),
            scores=scores,
            truncated=(
                0
                if run is None
                else sum(
                    1
                    for answer in run.answers.values()
                    if self._answer_final_status(answer) == "length"
                )
            ),
            notices=self._notices(run),
        )

    def _experiment_option(
        self, key: str, runs: Sequence[_StoredRun]
    ) -> ExperimentOption:
        most_answered: int = max((self._answered_count(run) for run in runs), default=0)
        return ExperimentOption(
            key=key,
            name=self._experiment_name(runs[0]),
            runs=len(runs),
            answered=most_answered,
            total=len(load_tasks(self.backend_root)),
        )

    def _provenance(self, run: _StoredRun, group: Sequence[_StoredRun]) -> Provenance:
        identity: dict[str, object] = self._mapping(
            run.manifest.get("generation_identity"), "generation_identity"
        )
        fields: dict[str, object] = self._mapping(identity.get("fields"), "fields")
        source_provenance: dict[str, object] = self._mapping(
            run.manifest.get("provenance"), "provenance"
        )
        declared: dict[str, object] = self._mapping(
            source_provenance.get("declared"), "declared"
        )
        measured: dict[str, object] = self._mapping(
            source_provenance.get("measured"), "measured"
        )
        reported_values: object = measured.get("reported", [])
        reported: list[ReportedCount] = []
        if isinstance(reported_values, list):
            for item in reported_values:
                data: dict[str, object] = self._mapping(item, "reported item")
                provider: object = data.get("provider")
                model: object = data.get("model")
                answers: object = data.get("answers")
                if (
                    isinstance(provider, str)
                    and isinstance(model, str)
                    and type(answers) is int
                ):
                    reported.append(
                        ReportedCount(provider=provider, model=model, answers=answers)
                    )
        route: object = declared.get("route", fields.get("route"))
        model_id: object = declared.get("model", fields.get("model"))
        declared_model: str = model_id if isinstance(model_id, str) else "not recorded"
        sampling_obj: object = declared.get("sampling", fields.get("sampling"))
        sampling: dict[str, object] = (
            sampling_obj if isinstance(sampling_obj, dict) else {}
        )
        thinking_obj: object = declared.get("thinking", fields.get("thinking"))
        thinking: Thinking = (
            thinking_obj
            if thinking_obj in ("on", "off", "unavailable")
            else "unavailable"
        )
        not_sent_obj: object = declared.get("not_sent")
        if "not_sent" not in declared and isinstance(sampling_obj, dict):
            not_sent_obj = [name for name in SAMPLING_FIELDS if name not in sampling]
        not_sent: list[str] | None = (
            [name for name in not_sent_obj if isinstance(name, str)]
            if isinstance(not_sent_obj, list)
            else None
        )
        names: set[tuple[str, str]] = {(item.provider, item.model) for item in reported}
        return Provenance(
            declared_repo=self._optional_string(declared.get("repo")),
            declared_revision=self._optional_string(declared.get("revision")),
            route=route if isinstance(route, str) else "not recorded",
            model_id=declared_model,
            routing=self._json_text(declared.get("routing")),
            reported=reported,
            mixed=len(names) > 1 or measured.get("mixed") is True,
            thinking=thinking,
            sampling=[
                SentField(name=name, value=self._json_text(value) or "null")
                for name, value in sampling.items()
            ],
            not_sent=not_sent,
            runs=len(group),
            distinct_answer_sets=self._distinct_answer_sets(group),
            generation_identity=run.handle.identity_hash,
            prompt_set=self._optional_string(fields.get("prompt_set")),
            check=self._checks.get(run.handle.identity_hash),
        )

    def _scores(
        self, run: _StoredRun, other: _StoredRun, tasks: Sequence[Task]
    ) -> list[Score]:
        scores: list[Score] = []
        for oracle in _ORACLES:
            denominator: int = 0
            passed: int = 0
            excluded: list[str] = []
            for task in tasks:
                left_answer: dict[str, object] | None = run.answers.get(task.task_id)
                right_answer: dict[str, object] | None = other.answers.get(task.task_id)
                left_verdict: dict[str, object] | None = run.verdicts.get(
                    oracle, {}
                ).get(task.task_id)
                right_verdict: dict[str, object] | None = other.verdicts.get(
                    oracle, {}
                ).get(task.task_id)
                if (
                    self._verdict_status(left_verdict) == "excluded"
                    or self._verdict_status(right_verdict) == "excluded"
                ):
                    excluded.append(task.task_id)
                    continue
                if not (
                    self._has_final_answer(left_answer)
                    and self._has_final_answer(right_answer)
                    and self._verdict_status(left_verdict) in ("passed", "failed")
                    and self._verdict_status(right_verdict) in ("passed", "failed")
                ):
                    continue
                denominator += 1
                if self._verdict_status(left_verdict) == "passed":
                    passed += 1
            identity: str | None = run.verdict_identities.get(oracle)
            scores.append(
                Score(
                    oracle=oracle,
                    passed=passed,
                    denominator=denominator,
                    pass_at_1=passed / denominator if denominator else None,
                    excluded=excluded,
                    verdict_identity=identity,
                )
            )
        return scores

    def _task_row(
        self,
        task: Task,
        left: _StoredRun | None,
        right: _StoredRun | None,
    ) -> TaskRow:
        left_cells: list[VerdictCell] = self._verdict_cells(left, task.task_id)
        right_cells: list[VerdictCell] = self._verdict_cells(right, task.task_id)
        left_answer: dict[str, object] | None = (
            None if left is None else left.answers.get(task.task_id)
        )
        right_answer: dict[str, object] | None = (
            None if right is None else right.answers.get(task.task_id)
        )
        left_hash: object = self._answer_prompt_hash(left_answer)
        right_hash: object = self._answer_prompt_hash(right_answer)
        same_prompt: bool | None = (
            left_hash == right_hash
            if isinstance(left_hash, str) and isinstance(right_hash, str)
            else None
        )
        return TaskRow(
            task_id=task.task_id,
            left=left_cells,
            right=right_cells,
            shared=self._has_final_answer(left_answer)
            and self._has_final_answer(right_answer),
            same_prompt=same_prompt,
        )

    def _task_detail(
        self,
        task: Task,
        left: _StoredRun | None,
        right: _StoredRun | None,
        tasks: Sequence[Task],
    ) -> TaskDetail:
        return TaskDetail(
            task_id=task.task_id,
            prompt=task.prompt,
            position=next(index for index, item in enumerate(tasks, 1) if item == task),
            count=len(tasks),
            left=self._task_side(left, task),
            right=self._task_side(right, task),
        )

    def _task_side(self, run: _StoredRun | None, task: Task) -> TaskSide:
        answer: dict[str, object] | None = (
            None if run is None else run.answers.get(task.task_id)
        )
        if answer is None:
            return TaskSide(
                input=None,
                output=None,
                verdicts=self._verdict_views(run, task.task_id),
            )
        final: dict[str, object] = self._mapping(answer.get("final"), "final")
        request: object = answer.get("request")
        input_view: InputView = self._input_view(request)
        answer_status: AnswerStatus = self._answer_final_status(answer)
        content_obj: object = final.get("content")
        content: str | None = content_obj if isinstance(content_obj, str) else None
        code: str | None = (
            extract_code(content, task.entry_point) if content is not None else None
        )
        reasoning_obj: object = final.get("reasoning")
        reasoning_field_obj: object = final.get("reasoning_field")
        finish_obj: object = final.get("finish_reason")
        usage: dict[str, object] = self._mapping(final.get("usage"), "usage")
        return TaskSide(
            input=input_view,
            output=OutputView(
                status=answer_status,
                content=content,
                reasoning=reasoning_obj if isinstance(reasoning_obj, str) else None,
                reasoning_field=(
                    reasoning_field_obj
                    if isinstance(reasoning_field_obj, str)
                    else None
                ),
                code=code,
                finish_reason=finish_obj if isinstance(finish_obj, str) else None,
                completion_tokens=self._optional_int(usage.get("completion_tokens")),
                attempts=self._attempt_count(answer),
            ),
            verdicts=self._verdict_views(run, task.task_id),
        )

    def _input_view(self, request: object) -> InputView:
        if request is None:
            return InputView(
                messages=[],
                sent=[],
                prompt_tokens=None,
                note="The archive did not record a request.",
            )
        data: dict[str, object] = self._mapping(request, "request")
        messages_value: object = data.get("messages", [])
        if not isinstance(messages_value, list):
            raise StoreError("Stored request messages must be a list.")
        messages: list[MessageView] = []
        for item in messages_value:
            message: dict[str, object] = self._mapping(item, "message")
            role: object = message.get("role")
            content: object = message.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                raise StoreError("Stored request message has invalid fields.")
            messages.append(MessageView(role=role, content=content))
        sent: list[SentField] = [
            SentField(name=name, value=self._json_text(value) or "null")
            for name, value in data.items()
            if name != "messages"
        ]
        usage: object = data.get("usage")
        prompt_tokens: object = (
            usage.get("prompt_tokens") if isinstance(usage, dict) else None
        )
        return InputView(
            messages=messages,
            sent=sent,
            prompt_tokens=prompt_tokens if type(prompt_tokens) is int else None,
            note="The recorded request body; headers and credentials are not stored.",
        )

    def _verdict_cells(self, run: _StoredRun | None, task_id: str) -> list[VerdictCell]:
        return [
            VerdictCell(
                oracle=oracle,
                status=self._verdict_status(
                    None if run is None else run.verdicts.get(oracle, {}).get(task_id)
                ),
                cause=self._verdict_cause(
                    None if run is None else run.verdicts.get(oracle, {}).get(task_id)
                ),
            )
            for oracle in _ORACLES
        ]

    def _verdict_views(self, run: _StoredRun | None, task_id: str) -> list[VerdictView]:
        values: list[VerdictView] = []
        for oracle in _ORACLES:
            record: dict[str, object] | None = (
                None if run is None else run.verdicts.get(oracle, {}).get(task_id)
            )
            status: VerdictStatus = self._verdict_status(record)
            cause: Cause | None = self._verdict_cause(record)
            values.append(
                VerdictView(
                    oracle=oracle,
                    status=status,
                    cause=cause,
                    owner=None if cause is None else OWNER[cause],
                    seconds=self._optional_float(
                        None if record is None else record.get("seconds")
                    ),
                    limit_seconds=self._optional_float(
                        None if record is None else record.get("limit_seconds")
                    ),
                    runner=self._optional_string(
                        None if record is None else record.get("runner")
                    ),
                    detail=(
                        ""
                        if record is None
                        else self._optional_string(record.get("detail")) or ""
                    ),
                )
            )
        return values

    def _notices(self, run: _StoredRun | None) -> list[str]:
        if run is None:
            return ["Choose a stored experiment."]
        answered: int = self._answered_count(run)
        total: int = self._total(run)
        notices: list[str] = []
        if answered < total:
            notices.append(
                f"{total - answered} task(s) have no final answer; resume generation "
                "with `uv run humaneval generate echo` or the matching route."
            )
        if not run.verdict_identities:
            notices.append("No verdicts stored; grade this run from the terminal.")
        elif any(len(records) < total for records in run.verdicts.values()):
            notices.append("Some verdicts are missing; rerun grading to resume.")
        return notices

    def _experiment_name(self, run: _StoredRun) -> str:
        fields: dict[str, object] = self._mapping(
            self._mapping(run.manifest.get("generation_identity"), "identity").get(
                "fields"
            ),
            "identity fields",
        )
        provenance: dict[str, object] = self._mapping(
            run.manifest.get("provenance"), "provenance"
        )
        declared: dict[str, object] = self._mapping(
            provenance.get("declared"), "declared"
        )
        name: object = declared.get("registry_entry", declared.get("archive"))
        if isinstance(name, str):
            return name
        model: object = declared.get("model", fields.get("model"))
        route: object = declared.get("route", fields.get("route"))
        if isinstance(model, str) and isinstance(route, str):
            return f"{model} via {route}"
        return str(run.manifest.get("run_id", "unnamed run"))

    def _run_option(self, run: _StoredRun) -> RunOption:
        total: int = self._total(run)
        answered: int = self._answered_count(run)
        state: RunState = (
            "empty" if answered == 0 else "complete" if answered == total else "partial"
        )
        source: object = run.manifest.get("source")
        if source not in ("generated", "imported"):
            raise StoreError("A stored run has an invalid source.")
        return RunOption(
            key=run.handle.run_id,
            label=self._created(run),
            state=state,
            answered=answered,
            total=total,
            source=source,
        )

    @staticmethod
    def _latest_run(runs: Sequence[_StoredRun]) -> _StoredRun:
        if not runs:
            raise StoreError("An experiment group has no runs.")
        return max(runs, key=StoreComparisonController._created)

    @staticmethod
    def _created(run: _StoredRun) -> str:
        value: object = run.manifest.get("created")
        return value if isinstance(value, str) else run.handle.run_id

    @staticmethod
    def _manifest_run_id(path: Path) -> str:
        value: dict[str, object] = StoreComparisonController._read_object(path)
        run_id: object = value.get("run_id")
        if not isinstance(run_id, str):
            raise StoreError(f"{path} has no run_id.")
        return run_id

    @staticmethod
    def _manifest_identity(path: Path) -> str:
        value: dict[str, object] = StoreComparisonController._read_object(path)
        identity: object = value.get("generation_identity")
        digest: object = identity.get("hash") if isinstance(identity, dict) else None
        if not isinstance(digest, str):
            raise StoreError(f"{path} has no generation hash.")
        return digest

    @staticmethod
    def _read_object(path: Path) -> dict[str, object]:
        try:
            value: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise StoreError(f"Could not read {path}: {error}") from error
        return StoreComparisonController._mapping(value, str(path))

    @staticmethod
    def _mapping(value: object, name: str) -> dict[str, object]:
        if not isinstance(value, dict):
            raise StoreError(f"Stored {name} must be a JSON object.")
        return value

    @staticmethod
    def _json_text(value: object) -> str | None:
        if value is None:
            return None
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise StoreError(f"Stored value is not JSON: {error}") from error

    @staticmethod
    def _optional_string(value: object) -> str | None:
        return value if isinstance(value, str) else None

    @staticmethod
    def _optional_float(value: object) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    @staticmethod
    def _optional_int(value: object) -> int | None:
        return value if type(value) is int else None

    @staticmethod
    def _answer_final_status(answer: Mapping[str, object]) -> AnswerStatus:
        final: object = answer.get("final")
        status: object = final.get("status") if isinstance(final, dict) else None
        if not _is_answer_status(status):
            raise StoreError("Stored answer has an invalid final status.")
        return status

    @staticmethod
    def _answer_prompt_hash(answer: Mapping[str, object] | None) -> object:
        return None if answer is None else answer.get("prompt_sha256")

    @staticmethod
    def _has_final_answer(answer: Mapping[str, object] | None) -> bool:
        return answer is not None and StoreComparisonController._answer_final_status(
            answer
        ) in ("ok", "length", "empty")

    @staticmethod
    def _verdict_status(record: Mapping[str, object] | None) -> VerdictStatus:
        if record is None:
            return "not_graded"
        status: object = record.get("status")
        if not _is_verdict_status(status):
            raise StoreError("Stored verdict has an invalid status.")
        return status

    @staticmethod
    def _verdict_cause(record: Mapping[str, object] | None) -> Cause | None:
        cause: object = None if record is None else record.get("cause")
        if cause is None:
            return None
        if not _is_cause(cause):
            raise StoreError("Stored verdict has an invalid cause.")
        return cause

    @staticmethod
    def _attempt_count(answer: Mapping[str, object]) -> int:
        attempts: object = answer.get("attempts")
        return len(attempts) if isinstance(attempts, list) else 0

    @staticmethod
    def _answered_count(run: _StoredRun) -> int:
        return sum(
            1
            for answer in run.answers.values()
            if StoreComparisonController._has_final_answer(answer)
        )

    @staticmethod
    def _total(run: _StoredRun) -> int:
        tasks: object = run.manifest.get("tasks")
        count: object = tasks.get("total") if isinstance(tasks, dict) else None
        if type(count) is not int:
            raise StoreError("Stored run has no integer task count.")
        return count

    @staticmethod
    def _dataset_hash(run: _StoredRun) -> object:
        dataset: object = run.manifest.get("dataset")
        return dataset.get("sha256") if isinstance(dataset, dict) else None

    @staticmethod
    def _prompts_known(run: _StoredRun) -> bool:
        return all(
            isinstance(answer.get("prompt_sha256"), str)
            for answer in run.answers.values()
        ) and bool(run.answers)

    @staticmethod
    def _distinct_answer_sets(runs: Sequence[_StoredRun]) -> int:
        sets: set[str] = set()
        for run in runs:
            answer_set: dict[str, object] = {}
            for task_id, record in sorted(run.answers.items()):
                final: object = record.get("final")
                if isinstance(final, dict):
                    answer_set[task_id] = {
                        "status": final.get("status"),
                        "content": final.get("content"),
                    }
            serialized: str = json.dumps(
                answer_set,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            sets.add(hashlib.sha256(serialized.encode("utf-8")).hexdigest())
        return len(sets)


def _is_answer_status(value: object) -> TypeGuard[AnswerStatus]:
    return value in _ANSWER_STATUSES


def _is_verdict_status(value: object) -> TypeGuard[VerdictStatus]:
    return value in _VERDICT_STATUSES


def _is_cause(value: object) -> TypeGuard[Cause]:
    return isinstance(value, str) and value in _CAUSES
