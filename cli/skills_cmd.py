"""`jcoder skills ...` -- see which skills the agent can use."""

from __future__ import annotations

import click
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()


def _library():
    from agent.config_loader import load_agent_config
    from agent.skills import SkillLibrary, SkillSettings

    cfg = load_agent_config(resolve_provider=False)     # no server is contacted
    try:
        settings = SkillSettings.from_config(cfg.skills)
    except ValueError as exc:
        raise click.ClickException(f"config/agent.yaml: {exc}") from exc
    return settings, SkillLibrary.from_settings(settings)


@click.group("skills")
def skills_cmd():
    """Skills: written instructions the agent loads when a task matches.

    A skill is a folder with a SKILL.md file.  JCoder reads them from its own
    `skills` folder and, read-only, from the Strata app.  Settings are in
    the `skills` block of config/agent.yaml.
    """


@skills_cmd.command("list")
def list_cmd():
    """Show every skill the agent can use and where it comes from."""
    settings, library = _library()
    if not settings.enabled:
        console.print("Skills are switched off (skills.enabled: false in config/agent.yaml).")
        return
    skills = library.all()
    if not skills:
        console.print("No skills found. Put a folder with a SKILL.md file under "
                      "`skills/`, or add skills in the Strata app.")
        return
    table = Table(title=f"Skills ({len(skills)})")
    table.add_column("Id", no_wrap=True)
    table.add_column("From", no_wrap=True)
    table.add_column("What it is for", overflow="fold")
    for skill in skills:
        text = skill.description
        table.add_row(escape(skill.id), skill.source,
                      escape(text if len(text) <= 150 else text[:147] + "..."))
    console.print(table)
    section = library.prompt_section()
    console.print(f"The list adds about {len(section) // 4} tokens to the agent's "
                  f"system prompt; a skill's text is loaded only when used.")
    if len(skills) > library.max_listed:
        console.print(f"[yellow][WARN][/yellow] only the first {library.max_listed} "
                      f"are shown to the agent (skills.max_listed).")


@skills_cmd.command("show")
@click.argument("skill_id")
def show_cmd(skill_id: str):
    """Print what the agent gets when it loads SKILL_ID."""
    _settings, library = _library()
    found, text = library.use(skill_id)
    if not found:
        raise click.ClickException(text)
    console.print(text, markup=False, highlight=False)
