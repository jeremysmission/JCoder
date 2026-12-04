"""Playbook side of the agent bridge (mixed into agent/bridge.py).

Before a run: the active playbook lessons that fit the task and the
working folder are put in front of the agent (``playbook_block``).
After a run: the lessons it was shown are credited with the outcome, and
the run is distilled into new candidate lessons, which start on probation
(``learn_lessons``).  See core/playbook.py for the why.
"""

from __future__ import annotations

import logging
from typing import Any, List, Tuple

log = logging.getLogger(__name__)


class BridgePlaybookMixin:
    """Attributes used from the host class: agent, playbook, distiller,
    playbook_in_prompt."""

    def _working_dir(self) -> str:
        tools = getattr(getattr(self, "agent", None), "_tools", None)
        return str(getattr(tools, "working_dir", ".") or ".")

    def playbook_block(self, task: str) -> Tuple[str, List[int]]:
        """Prompt text of the lessons for ``task`` and their ids ("" and []
        when the playbook is off, empty, or has nothing that applies)."""
        store = getattr(self, "playbook", None)
        if store is None or not getattr(self, "playbook_in_prompt", False):
            return "", []
        try:
            from core.lesson_distiller import scopes_for
            lessons = store.select(task, scopes_for(self._working_dir(), task))
            return store.render(lessons), [lesson.lesson_id for lesson in lessons]
        except Exception as exc:
            log.warning("Playbook select: %s", exc)
            return "", []

    def learn_lessons(self, task: str, result: Any) -> List[Any]:
        """Credit the lessons this run was shown, then distil the run into
        new candidates (one model call).  Returns the stored lessons."""
        store = getattr(self, "playbook", None)
        if store is None:
            return []
        shown = list(getattr(self, "_playbook_shown", []) or [])
        self._playbook_shown = []
        if shown:
            try:
                from core.outcome_verification import verified_reward
                reward = verified_reward(getattr(result, "verification", None))
                store.record_use(shown, None if reward is None else reward == 1.0)
            except Exception as exc:
                log.warning("Playbook tally: %s", exc)
        distiller = getattr(self, "distiller", None)
        if distiller is None:
            return []
        stored = []
        try:
            for lesson in distiller.distill(task, result, working_dir=self._working_dir()):
                kept = store.add(lesson)
                if kept is not None:
                    stored.append(kept)
        except Exception as exc:
            log.warning("Playbook distil: %s", exc)
        if stored:
            log.info("Playbook: %d lesson(s) from this run, on probation until checked: %s",
                     len(stored), ", ".join(l.label for l in stored))
        return stored
