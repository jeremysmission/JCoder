# Self-learning: the playbook loop

JCoder's model is not retrained. It learns the way the 2026 research on
self-improving agents recommends for a fixed model: by keeping short written
lessons, checking them before use, and putting the good ones in front of the
agent. This page explains the loop, its commands and settings, and what it
is based on.

## The loop

```
 agent run ──► one model call drafts up to 3 lessons ──► playbook (probation)
     ▲                                                          │
     │                                              gate: try each lesson on
     │                                              self-checking coding tasks
     │                                                          │
     │            active lessons (checked) ◄──── broke nothing ─┤
     │                     │                                    └─ broke a task ─► retired
     └──── put in the ─────┘
           agent's prompt; each use is tallied
```

1. **Write.** After every agent task (`agent run`, autopilot goals, resume)
   one model call reads the task, the tool steps and whether the run
   succeeded, and writes at most three rules that would help a *different*
   task: "Run a quick check of a new function before finishing". Failed runs
   teach as well as successful ones. A rule that only restates the task is
   thrown away. Web pages, search results and memories the agent read are
   not shown to this call, so text planted in them cannot become a rule.
2. **Keep the evidence.** Each lesson keeps the run it came from: task,
   tool steps, outcome and why the model drew the lesson.
3. **Curate.** A lesson that says what an existing one says is merged into
   it (the wording is kept, the evidence and "taught by N runs" grow), not
   added again. Lessons are kept per project, per language and globally, so a
   Go habit never reaches a Python task. Each scope holds at most 40 active
   lessons; the store holds at most 1000.
4. **Gate.** A new lesson starts on *probation* and is not used. The gate
   solves a bank of coding tasks that check themselves (a test prints PASS),
   once without the lesson and once with it. A lesson that breaks any task
   that passed without it is *retired*; one that breaks nothing is
   *active*. With `--require-gain` it must also fix a task. The default bank
   is the twenty challenges of the flywheel experiment; `--bank FILE` takes
   your own. Code written by the model runs in the isolated sandbox.
5. **Use.** Before each run the active lessons of the run's scopes go into
   the agent's prompt, those that share words with the task first, at most
   eight and 1,400 characters. The agent can call `lesson_evidence L3` to read
   the run a lesson came from before relying on it.
6. **Watch.** Every run that was shown a lesson is tallied. A lesson used
   five times or more whose runs mostly failed goes back on probation to be
   checked again.

Model cost per task: the agent's own calls plus one. The active learner used
to add seven calls per task (it re-asked the task to measure uncertainty);
those are off (`active_learner_model_calls: false`).

## Commands

| Command | What it does | Model |
|---|---|---|
| `agent playbook list [--status active] [--scope lang:python]` | Lessons with status, scope, runs that taught them, uses and how many went well | no |
| `agent playbook show L3` | One lesson with its evidence | no |
| `agent playbook add "RULE" [--when ...] [--avoid] [--scope ...]` | Write a rule yourself; it is active at once | no |
| `agent playbook promote L3` / `retire L3` / `probation L3` | Change a status by hand | no |
| `agent playbook gate [--limit N] [--mode agent\|code] [--bank FILE] [--require-gain] [--dry-run]` | Check lessons on probation | yes |
| `agent autopilot` | Works through study goals, then gates up to five new lessons | yes |

`--mode agent` (default) has the real agent solve each task with its tools in
a scratch folder; `--mode code` asks for the code in one reply, which is
cheaper and checks rules about writing code only. Gate runs are not fed back
into the learning stores.

## Settings

Under `agent.self_learning` in `config/agent.yaml`:

| Setting | Default | Meaning |
|---|---|---|
| `playbook_enabled` | true | Keep a playbook at all |
| `playbook_in_prompt` | true | Put active lessons in front of the agent |
| `playbook_distill` | true | One model call after each task to write lessons |
| `playbook_max_active_per_scope` | 40 | Cap per project, language and global |
| `playbook_gate_after_autopilot` | true | Gate new lessons when self-study ends |
| `playbook_gate_limit` | 5 | Lessons checked per autopilot run |
| `active_learner_model_calls` | false | The old seven-call uncertainty sampling |
| `learned_context` | false | Also put raw earlier answers in the prompt (not recommended, see below) |

The playbook lives in `_playbook/playbook.db` under the JCoder data root.

## Why it is built this way

- **Rules, not transcripts.** Replaying whole earlier runs misleads an agent
  on new tasks, hard ones most; condensed lessons transfer much better
  ([2604.27003](https://arxiv.org/abs/2604.27003),
  [2604.14004](https://arxiv.org/html/2604.14004),
  [2609.35808](https://arxiv.org/html/2609.35808)). This is why
  `learned_context`, which inserts raw earlier answers, stays off.
- **Edit the playbook a little at a time.** ACE (ICLR 2026) keeps an evolving
  playbook updated by small additions and merges, which avoids losing detail
  to repeated rewriting ([2510.04618](https://arxiv.org/abs/2510.04618)). A
  rules file grown from accepted review comments stopped covered error types
  from recurring in a coding deployment
  ([2607.13091](https://arxiv.org/abs/2607.13091)).
- **Evidence beside each lesson.** Linking a lesson to the run it came from
  and letting the agent read it reduced the tasks memory broke from 6.5% to
  4.5% (WikiTrace, [2611.14320](https://arxiv.org/pdf/2611.14320)). That work
  also counts regressions separately from gains, as the gate does.
- **Check before use.** Skill and rule edits accepted only on held-out
  improvement (SkillOpt, [2605.23904](https://arxiv.org/abs/2605.23904);
  VALVE, [2609.32990](https://arxiv.org/pdf/2609.32990)).
- **Small, curated, scoped.** Add / merge / drop with a bounded bank
  (CODESKILL, [2605.25430](https://arxiv.org/abs/2605.25430)); separate
  playbooks per family of tasks to limit interference (RIZZ,
  [2606.20638](https://arxiv.org/pdf/2606.20638)); a single ever-growing
  playbook eventually hurts hard tasks (KACE,
  [2606.00532](https://arxiv.org/pdf/2606.00532)).
- **Failures teach too** ([2610.27495](https://arxiv.org/abs/2610.27495)).

Most of these results are the authors' own and gains are typically a few
points; the loop is built to be measured on your model, not assumed to help.

## Limits

- The gate is only as steady as the model. Run it at low temperature and
  treat a one-task difference as weak evidence; the default bank has twenty
  tasks.
- Without `--require-gain` a lesson that changes nothing is promoted. That
  is the "do no harm" bar; the stricter bar seldom fires on a small bank.
- Lessons are matched to tasks by shared words, not meaning.
- Nothing here has been measured with the real model yet. To measure:
  gate the probation lessons, then compare the flywheel score with
  `playbook_in_prompt` on and off.
