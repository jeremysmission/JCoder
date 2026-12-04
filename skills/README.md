# Skills

Put a skill here as a folder with a `SKILL.md` file:

```
skills/
  my-skill/
    SKILL.md          # header (name, description) + instructions
    scripts/          # optional
    references/       # optional
```

```markdown
---
name: my-skill
description: "What it does. Use when ... (this line is what the agent sees)."
---

# My skill

1. First step.
```

The agent sees each skill's name and description, loads the instructions
with its `use_skill` tool when a task matches, and reads the other files
with `read_skill_file`. Skills added in the Strata app are picked up
automatically and need not be copied here; a skill in this folder wins over
a Strata skill with the same folder name.

`python main.py skills list` shows what the agent can use. Settings are in
the `skills` block of `config/agent.yaml`.
