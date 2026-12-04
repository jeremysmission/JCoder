"""Offline negative controls for lesson verification and bounded reuse."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from core.playbook import ACTIVE, PROBATION, Lesson, PlaybookStore
from core.playbook_gate import GateTask, PlaybookGate, check


def task(name="sum"):
    return GateTask(name, "Sum a list", "Return the sum of integer inputs",
                    "assert f([1, 2]) == 3\nprint('PASS')", "f")


def active(store, rule="Check regression tests before declaring a repair complete", **kw):
    lesson = store.add(Lesson(rule=rule, **kw))
    store.set_status(lesson.lesson_id, ACTIVE)
    return store.get(lesson.lesson_id)


def test_printing_pass_then_exiting_cannot_skip_the_judge():
    ok, _ = check("print('PASS')\nraise SystemExit(0)", task())
    assert not ok
    assert check("def f(xs): return sum(xs)", task())[0]
    assert not check("def f(xs): return 0", task())[0]


@pytest.mark.parametrize("bank", [[], [task()]])
def test_empty_or_all_failed_gate_cannot_promote(tmp_path, bank):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    lesson = store.add(Lesson(rule="Inspect boundary conditions before coding"))
    verdict = PlaybookGate(store, lambda *_: False, tasks=bank).check(lesson)
    assert verdict.status == PROBATION


def test_baseline_cache_keys_the_actual_task_not_only_its_id(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    calls = []
    gate = PlaybookGate(store, lambda t, _: calls.append(t.test_code) or bool(t.test_code), tasks=[])
    a, b = task(), task()
    b.test_code = "assert f([]) == 0\nprint('PASS')"
    gate.baseline(a)
    gate.baseline(b)
    assert len(calls) == 2


def test_training_origin_is_not_a_transfer_gate_task(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    t = task()
    lesson = store.add(Lesson(rule="Inspect boundary conditions before coding",
                              evidence=[{"task_id": t.task_id, "task": t.prompt()}]))
    gate = PlaybookGate(store, lambda *_: True, tasks=[t])
    assert gate.check(lesson).status == PROBATION


def test_opposite_negated_rule_is_not_merged(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    a = store.add(Lesson(rule="Run all regression tests before changing generated files"))
    b = store.add(Lesson(rule="Do not run all regression tests before changing generated files"))
    assert a.lesson_id != b.lesson_id


def test_activation_of_low_record_candidate_still_enforces_cap(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"), max_active_per_scope=1)
    first = active(store)
    store.record_use([first.lesson_id], True)
    second = store.add(Lesson(rule="Pin exact dependency versions before a release"))
    store.record_use([second.lesson_id], False)
    store.set_status(second.lesson_id, ACTIVE)
    assert store.counts()[ACTIVE] == 1
    assert store.get(second.lesson_id).status == ACTIVE


def test_prompt_bound_includes_header_and_skips_a_nonfitting_rule(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    active(store, rule="Inspect boundary input " + "carefully " * 20)
    small = active(store, rule="Check boundary input cases")
    selected = store.select("Inspect boundary input carefully", [], max_chars=330)
    assert len(store.render(selected)) <= 330
    assert small.lesson_id in [x.lesson_id for x in selected]


def test_duplicate_exposure_ids_are_tallied_once_and_unknown_is_not_failure(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    lesson = active(store)
    for _ in range(100):
        store.record_use([lesson.lesson_id, lesson.lesson_id], None)
    final = store.get(lesson.lesson_id)
    assert final.uses == 100
    assert final.successes == 0 and final.verified_uses == 0
    assert final.status == ACTIVE


def test_legacy_counters_are_preserved_but_not_retroactively_verified(tmp_path):
    path = tmp_path / "legacy.db"
    store = PlaybookStore(str(path))
    lesson = active(store)
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE lessons SET uses=90,successes=80 WHERE lesson_id=?", (lesson.lesson_id,))
        conn.execute("ALTER TABLE lessons DROP COLUMN verified_uses")
        conn.execute("ALTER TABLE lessons DROP COLUMN verified_successes")
        conn.execute("ALTER TABLE lessons DROP COLUMN origins_complete")
        conn.execute("DROP TABLE lesson_origins")
    reopened = PlaybookStore(str(path)).get(lesson.lesson_id)
    assert (reopened.uses, reopened.successes) == (90, 80)
    assert (reopened.verified_uses, reopened.verified_successes) == (0, 0)
    assert reopened.origins_complete is False
    assert PlaybookGate(store, lambda *_: True, tasks=[task()]).check(reopened).status == PROBATION


def test_verified_failures_demote_while_unknown_exposures_do_not(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    lesson = active(store)
    for _ in range(5):
        store.record_use([lesson.lesson_id], False)
    final = store.get(lesson.lesson_id)
    assert final.verified_uses == 5 and final.verified_successes == 0
    assert final.status == PROBATION


def test_distiller_labels_completion_as_unverified_not_correct():
    from core.lesson_distiller import LessonDistiller
    prompts = []
    result = SimpleNamespace(success=True, summary="I fixed it", steps=[], verification=None)
    distiller = LessonDistiller(lambda p: prompts.append(p) or json.dumps([
        {"rule": "Check regression tests before finishing", "why": "completion lacked a test"}]))
    lesson = distiller.distill("Repair the parser", result)[0]
    assert "unverified" in prompts[0].lower()
    assert lesson.evidence[0]["success"] is None
    assert lesson.evidence[0]["reported_completion"] is True


def test_distiller_limit_is_bounded_even_when_configured_unreasonably():
    from core.lesson_distiller import LessonDistiller
    d = LessonDistiller(lambda _: "[]", limit=100000)
    assert d.limit <= 3


def test_different_numeric_constraints_are_not_merged(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    a = store.add(Lesson(rule="Keep every generated source module under 100 lines"))
    b = store.add(Lesson(rule="Keep every generated source module under 500 lines"))
    assert a.lesson_id != b.lesson_id


def test_unknown_judge_is_not_a_known_failed_gate_outcome(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    lesson = store.add(Lesson(rule="Inspect boundary conditions before coding"))
    def solve(t, lessons):
        if lessons:
            raise ConnectionRefusedError("verifier unavailable")
        return True
    verdict = PlaybookGate(store, solve, tasks=[task()]).check(lesson)
    assert verdict.status == PROBATION and verdict.broke == []
    assert verdict.inconclusive == ["sum"]


def test_sandbox_unavailable_returns_unknown(monkeypatch):
    import scripts.sandbox_exec as sandbox
    def unavailable(*args, **kwargs):
        raise OSError("sandbox unavailable")
    monkeypatch.setattr(sandbox, "run_isolated", unavailable)
    assert check("def f(xs): return sum(xs)", task())[0] is None


def test_frontier_ignores_feedback_retries_and_unknown_outcomes():
    from core.playbook_train import frontier
    rows = [{"task": "hard", "pass": False, "attempt": "first"},
            {"task": "hard", "pass": True, "attempt": "retry"},
            {"task": "unknown", "pass": None}]
    assert frontier(rows) == {}


def test_unknown_training_judge_does_not_teach_a_failure(tmp_path):
    from core.playbook_train import Attempt, PlaybookTrainer
    store = PlaybookStore(str(tmp_path / "pb.db"))
    class NoDistillation:
        def distill_attempts(self, *args, **kwargs):
            pytest.fail("Unavailable oracle must not be called a training failure")
    trainer = PlaybookTrainer(store, NoDistillation(), lambda *_: Attempt(None, "judge unavailable"))
    report = trainer.train([task()])
    assert report.inconclusive == 1 and report.failed == 0 and report.tasks == 1


@pytest.mark.parametrize("partial_file", [False, True])
def test_training_callback_exception_remains_unknown(tmp_path, monkeypatch, partial_file):
    from core.playbook_train import PlaybookTrainer, agent_attempt_fn
    import core.playbook_train as training

    work = tmp_path / "scratch"
    work.mkdir()
    calls, distilled = [], []

    def unavailable(*_args):
        calls.append(True)
        if partial_file:
            (work / "solution.py").write_text("def f(xs): return 0", encoding="utf-8")
        raise RuntimeError("private backend diagnostic must not become lesson evidence")

    if partial_file:
        def must_not_judge(*_args):
            pytest.fail("An interrupted callback must not certify a partial artifact")
        monkeypatch.setattr(training, "check", must_not_judge)

    class Distiller:
        def distill_attempts(self, *_args, **_kwargs):
            distilled.append(True)
            return []

    answers = tmp_path / "answers.jsonl"
    store = PlaybookStore(str(tmp_path / "playbook.db"))
    trainer = PlaybookTrainer(store, Distiller(), agent_attempt_fn(unavailable, str(work)),
                              retry=True, answers_path=str(answers))
    report = trainer.train([task()])
    assert report.inconclusive == 1 and report.failed == 0 and report.tasks == 1
    assert report.fixed_on_retry == 0 and report.passed_first == 0
    assert calls == [True] and distilled == []
    rows = [json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["pass"] is None
    assert "RuntimeError" in rows[0]["detail"]
    assert "private backend diagnostic" not in rows[0]["detail"]


@pytest.mark.parametrize("code, passed", [
    ("def f(xs): return sum(xs)", True),
    ("def f(xs): return 0", False),
    (None, False),
])
def test_completed_training_callback_preserves_real_judge_outcome(tmp_path, code, passed):
    from core.playbook_train import PlaybookTrainer, agent_attempt_fn

    work = tmp_path / "scratch"
    work.mkdir()
    distilled = []

    def completed(*_args):
        if code is not None:
            (work / "solution.py").write_text(code, encoding="utf-8")
        return SimpleNamespace(iterations=1, total_tokens=10)

    class Distiller:
        def distill_attempts(self, *_args, **_kwargs):
            distilled.append(True)
            return []

    trainer = PlaybookTrainer(PlaybookStore(str(tmp_path / "playbook.db")), Distiller(),
                              agent_attempt_fn(completed, str(work)), retry=False)
    report = trainer.train([task()])
    assert report.inconclusive == 0
    assert report.passed_first == int(passed)
    assert report.failed == int(not passed)
    assert len(distilled) == int(not passed)


def test_gate_and_trainer_refuse_unowned_worktree_without_deleting_files(tmp_path):
    from core.playbook_gate import agent_solver
    from core.playbook_train import agent_attempt_fn
    folder = tmp_path / "project"
    folder.mkdir()
    inside = folder / "valuable.txt"
    outside = tmp_path / "outside.txt"
    inside.write_text("keep inside")
    outside.write_text("keep outside")
    def must_not_run(*args):
        pytest.fail("Agent cannot run in an unowned experiment directory")
    assert agent_solver(must_not_run, workdir=str(folder))(task(), "") is None
    with pytest.raises(ValueError, match="nonempty unowned"):
        agent_attempt_fn(must_not_run, str(folder))(task(), "")
    assert inside.read_text() == "keep inside" and outside.read_text() == "keep outside"


def test_owned_scratch_checks_marker_before_cleanup(tmp_path):
    from core.playbook_scratch import PlaybookScratch
    scratch = PlaybookScratch(str(tmp_path / "scratch"))
    root = __import__("pathlib").Path(scratch.reset())
    data = root / "leftover.txt"
    data.write_text("temporary")
    scratch.reset()
    assert not data.exists()
    data.write_text("do not delete after ownership loss")
    (root / scratch.MARKER).write_text('{}')
    with pytest.raises(ValueError, match="marker changed"):
        scratch.reset()
    assert data.exists()


def test_owned_scratch_does_not_follow_nested_directory_links(tmp_path):
    from core.playbook_scratch import PlaybookScratch
    scratch = PlaybookScratch(str(tmp_path / "scratch"))
    root = __import__("pathlib").Path(scratch.reset())
    target = tmp_path / "outside"
    target.mkdir()
    sentinel = target / "valuable.txt"
    sentinel.write_text("keep")
    nested = root / "nested"
    nested.mkdir()
    link = nested / "external"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlink creation unavailable: {exc}")
    scratch.reset()
    assert sentinel.read_text() == "keep" and not nested.exists()


def test_judged_training_provenance_is_kept_out_of_its_gate(tmp_path):
    from core.lesson_distiller import LessonDistiller
    from core.playbook_train import Attempt, PlaybookTrainer
    store = PlaybookStore(str(tmp_path / "pb.db"))
    outcomes = iter([Attempt(False, "assertion failed"), Attempt(True, "protected test passed")])
    distiller = LessonDistiller(lambda _: json.dumps([{
        "rule": "Test empty integer collections before finishing", "scope": "language"}]))
    report = PlaybookTrainer(store, distiller, lambda *a, **kw: next(outcomes)).train([task()])
    lesson = store.get(int(report.lessons_added[0][1:]))
    assert lesson.evidence[0]["task_fingerprint"] == task().fingerprint()
    assert PlaybookGate(store, lambda *_: True, tasks=[task()]).tasks_for(lesson) == []


def test_gate_does_not_certify_a_project_rule_on_an_unrelated_python_bank(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    lesson = store.add(Lesson(rule="Pin dependencies using this repository lockfile", scope="project:alpha"))
    verdict = PlaybookGate(store, lambda *_: True, tasks=[task()]).check(lesson)
    assert verdict.status == PROBATION


def test_missing_program_expected_output_is_not_an_empty_expected_answer():
    t = GateTask("bad", "Read input", "Solve it", "", "",
                 io_tests=[{"input": "123"}])
    assert check("pass", t)[0] is None


def test_print_only_oracle_is_not_a_correctness_gate():
    t = task()
    t.test_code = "print('PASS')"
    assert check("def f(xs): return 0", t)[0] is None


def test_distilling_unknown_attempts_does_not_call_them_hidden_test_failures():
    from core.lesson_distiller import LessonDistiller
    def no_call(_):
        pytest.fail("Unknown judge feedback must not be represented as failed tests")
    assert LessonDistiller(no_call).distill_attempts("Sum", [{"ok": None}]) == []


def test_attempt_prompt_is_bounded_for_oversized_history():
    from core.lesson_distiller import describe_attempts
    text = describe_attempts([{"ok": False, "code": "x" * 100000,
                               "detail": "z" * 100000}] * 100, code_chars=100000)
    assert len(text) < 7000


def test_origins_outlive_the_last_five_display_evidence_records(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    first_task = None
    for index in range(8):
        t = task(str(index))
        t.description += f" in variant {index}"
        first_task = first_task or t
        lesson = store.add(Lesson(rule="Inspect integer boundary conditions before coding",
            evidence=[{"task_id": t.task_id, "task_fingerprint": t.fingerprint(), "task": t.prompt()}]))
    assert len(lesson.evidence) == 5
    assert not any(ev["task_id"] == first_task.task_id for ev in lesson.evidence)
    reopened = PlaybookStore(store.db_path)
    lesson = reopened.get(lesson.lesson_id)
    assert lesson.origins_complete
    assert PlaybookGate(reopened, lambda *_: True, tasks=[first_task]).tasks_for(lesson) == []


def test_renaming_a_training_task_does_not_make_it_held_out():
    a, b = task("train-name"), task("holdout-name")
    b.description = "  Return the sum of integer inputs  "
    assert a.fingerprint() == b.fingerprint()
    b.test_code = "assert f([]) == 0\nprint('PASS')"
    assert a.fingerprint() != b.fingerprint()


def test_initial_large_evidence_batch_retains_all_origin_ids(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    lesson = store.add(Lesson(rule="Inspect integer boundary conditions before coding",
                              evidence=[{"task_id": str(i)} for i in range(10)]))
    assert len(lesson.evidence) == 5
    assert "id:0" in store.origins(lesson.lesson_id)


def test_purging_lessons_cascades_to_origin_rows(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"), max_lessons=10)
    for index, word in enumerate("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split()):
        store.add(Lesson(rule=f"Check configuration number {index} before deploying",
                         evidence=[{"task_id": word}]))
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT count(*) FROM lesson_origins o LEFT JOIN lessons l "
                            "ON o.lesson_id=l.lesson_id WHERE l.lesson_id IS NULL").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM lesson_origins").fetchone()[0] == 10


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows junction behavior")
def test_owned_scratch_removes_junction_without_traversing_target(tmp_path):
    import subprocess
    from pathlib import Path
    from core.playbook_scratch import PlaybookScratch
    scratch = PlaybookScratch(str(tmp_path / "scratch"))
    root = Path(scratch.reset())
    target = tmp_path / "external"
    target.mkdir()
    sentinel = target / "valuable.txt"
    sentinel.write_text("keep external")
    link = root / "external-junction"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                          capture_output=True, text=True)
    assert made.returncode == 0, made.stderr
    scratch.reset()
    assert not link.exists() and sentinel.read_text() == "keep external"


def test_python_only_gate_cannot_certify_go_even_with_a_scope_tag(tmp_path):
    store = PlaybookStore(str(tmp_path / "pb.db"))
    lesson = store.add(Lesson(rule="Run go vet after changing concurrency primitives", scope="lang:go"))
    t = task()
    t.scopes = ["lang:go"]
    assert PlaybookGate(store, lambda *_: True, tasks=[t]).check(lesson).status == PROBATION
