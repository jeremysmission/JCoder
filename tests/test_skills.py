"""
Skills: SKILL.md folders the agent can load on demand (agent/skills.py).

Every skill here is written into tmp_path; the Strata app's real skill
folder is never read.
"""

import os
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.skills import (
    SOURCE_JCODER, SOURCE_STRATA, SkillLibrary, SkillSettings, parse_skill,
    strata_skills_dir,
)
from agent.tool_policy import ToolPolicy
from agent.tools import ToolRegistry


def _skill(folder: Path, name: str, description: str = "", body: str = "Do the thing.\n",
           header: bool = True, files=None) -> Path:
    root = folder / name
    root.mkdir(parents=True)
    text = body
    if header:
        text = f"---\nname: {name}\ndescription: \"{description}\"\n---\n\n{body}"
    (root / "SKILL.md").write_text(text, encoding="utf-8")
    for rel, content in (files or {}).items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def _no_real_strata(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("STRATA_SKILLS_DIR", raising=False)


class TestParsing:
    def test_header_gives_name_and_description(self, tmp_path):
        root = _skill(tmp_path, "code-review", "Reviews a diff. Use when asked to review.",
                      "# Code review\n\n1. Read the diff.\n")
        skill = parse_skill(root, SOURCE_STRATA)
        assert (skill.id, skill.name, skill.source) == ("code-review", "code-review", "strata")
        assert skill.description == "Reviews a diff. Use when asked to review."
        assert skill.body() == "# Code review\n\n1. Read the diff."      # no header

    def test_no_header_uses_the_first_line_of_prose(self, tmp_path):
        root = _skill(tmp_path, "plain", body="# Title\n\nExplains the plain way.\nMore.\n",
                      header=False)
        skill = parse_skill(root)
        assert skill.name == "plain" and skill.description == "Explains the plain way."

    def test_broken_header_still_loads_under_the_folder_name(self, tmp_path):
        root = tmp_path / "odd"
        root.mkdir()
        (root / "SKILL.md").write_text("---\nname: [unclosed\n---\n\nBody text.\n",
                                       encoding="utf-8")
        skill = parse_skill(root)
        assert skill.id == "odd" and skill.name == "odd" and skill.body() == "Body text."

    @pytest.mark.parametrize("make", ["missing", "empty", "huge", "bad-name"])
    def test_unusable_folders_are_skipped(self, tmp_path, make):
        root = tmp_path / ("bad name!" if make == "bad-name" else "s")
        root.mkdir()
        if make == "empty":
            (root / "SKILL.md").write_text("---\nname: s\n---\n", encoding="utf-8")
        elif make == "huge":
            (root / "SKILL.md").write_text("x" * 600_000, encoding="utf-8")
        elif make == "bad-name":
            (root / "SKILL.md").write_text("Body.\n", encoding="utf-8")
        assert parse_skill(root) is None

    def test_long_body_is_cut_with_a_way_to_read_on(self, tmp_path):
        root = _skill(tmp_path, "long", "d", "A" * 500)
        text = parse_skill(root).body(max_chars=100)
        assert text.startswith("A" * 100) and "offset=100" in text and len(text) < 400


class TestLibrary:
    def test_earlier_folder_wins_and_disabled_ids_are_hidden(self, tmp_path):
        mine, strata = tmp_path / "mine", tmp_path / "strata"
        _skill(mine, "review", "my version")
        _skill(strata, "review", "strata version")
        _skill(strata, "pdf", "pdf things")
        _skill(strata, "xlsx", "sheets")
        lib = SkillLibrary.from_dirs([(mine, SOURCE_JCODER), (strata, SOURCE_STRATA),
                                      (tmp_path / "absent", SOURCE_JCODER)],
                                     disabled=["xlsx"])
        assert [s.id for s in lib.all()] == ["pdf", "review"]
        assert lib.get("review").description == "my version"
        assert lib.get("review").source == SOURCE_JCODER

    def test_ids_are_found_however_they_are_written(self, tmp_path):
        _skill(tmp_path, "test-driven-development", "tdd")
        lib = SkillLibrary.from_dirs([(tmp_path, SOURCE_STRATA)])
        for spelling in ("test-driven-development", "Test Driven Development",
                         "ws-test-driven-development", "my-test_driven_development"):
            assert lib.get(spelling).id == "test-driven-development", spelling
        assert lib.get("nothing-like-it") is None

    def test_prompt_section_lists_one_line_per_skill(self, tmp_path):
        _skill(tmp_path, "alpha", "First skill. " + "x" * 400)
        _skill(tmp_path, "beta", "Second skill.")
        lib = SkillLibrary.from_dirs([(tmp_path, SOURCE_JCODER)])
        section = lib.prompt_section(131072)
        lines = section.splitlines()
        assert lines[0] == "## Skills" and "use_skill" in section
        assert "- beta: Second skill." in lines
        alpha = next(line for line in lines if line.startswith("- alpha"))
        assert len(alpha) < 240 and alpha.endswith("...")
        assert "Do the thing" not in section            # bodies are not in the prompt

        small = lib.prompt_section(8192)                # small model: names only
        assert "- alpha" in small.splitlines() and "First skill" not in small
        assert SkillLibrary().prompt_section() == ""

    def test_max_listed_caps_the_prompt(self, tmp_path):
        for i in range(5):
            _skill(tmp_path, f"s{i}", f"skill {i}")
        lib = SkillLibrary.from_dirs([(tmp_path, SOURCE_JCODER)], max_listed=2)
        section = lib.prompt_section()
        assert "- s0: skill 0" in section and "- s2" not in section
        assert "(3 more not listed)" in section
        assert lib.use("s4")[0] is True                 # still usable by id

    def test_use_returns_instructions_and_bundled_files(self, tmp_path):
        _skill(tmp_path, "audit", "Audits a file.", "Run scripts/check.py first.\n",
               files={"scripts/check.py": "print('ok')\n", "references/guide.md": "Guide.\n",
                      ".hidden.json": "{}", "scripts/__pycache__/check.pyc": b"\x00"})
        lib = SkillLibrary.from_dirs([(tmp_path, SOURCE_JCODER)])
        found, text = lib.use("audit")
        assert found and "Run scripts/check.py first." in text
        assert "- references/guide.md" in text and "- scripts/check.py" in text
        assert ".hidden.json" not in text and "pyc" not in text
        assert str(tmp_path / "audit") in text          # full path, to run a script

        found, text = lib.use("nope")
        assert not found and "audit" in text            # says what exists

    def test_read_file_stays_inside_the_skill(self, tmp_path):
        _skill(tmp_path, "audit", "d", files={"references/guide.md": "0123456789" * 10,
                                              "logo.png": b"\x89PNG"})
        _skill(tmp_path, "other", "d", "Other skill's secret text.\n")
        (tmp_path / "outside.txt").write_text("outside", encoding="utf-8")
        lib = SkillLibrary.from_dirs([(tmp_path, SOURCE_JCODER)])

        assert lib.read_file("audit", "references/guide.md") == (True, "0123456789" * 10)
        ok, part = lib.read_file("audit", "references/guide.md", offset=95, max_chars=3)
        assert ok and part.startswith("567") and "offset=98" in part
        assert lib.read_file("audit", "SKILL.md")[0] is True

        for bad in ("../outside.txt", "..\\other\\SKILL.md", "/etc/passwd",
                    "C:/Windows/win.ini", "references/../../other/SKILL.md", ""):
            ok, message = lib.read_file("audit", bad)
            assert not ok and "secret" not in message and "outside" != message, bad
        ok, message = lib.read_file("audit", "logo.png")
        assert not ok and "not a text file" in message
        assert lib.read_file("audit", "missing.md")[0] is False
        assert lib.read_file("nope", "x.md")[0] is False


class TestSettings:
    def test_defaults_and_overrides(self):
        settings = SkillSettings.from_config(None)
        assert settings.enabled and settings.use_strata and settings.dirs == ["skills"]
        settings = SkillSettings.from_config({
            "enabled": False, "dirs": ["a", "b"], "use_strata": False,
            "disabled": ["x"], "max_listed": 5, "max_body_chars": 100})
        assert (settings.enabled, settings.dirs, settings.max_listed) == (False, ["a", "b"], 5)

    @pytest.mark.parametrize("bad", [
        {"enabled": "yes"}, {"dirs": "skills"}, {"max_listed": -1},
        {"max_body_chars": "big"}, {"use_strata": 1}, {"folders": ["x"]},
    ])
    def test_bad_values_are_refused(self, bad):
        with pytest.raises(ValueError, match="skills"):
            SkillSettings.from_config(bad)

    def test_folders_resolve_against_the_install_not_the_working_dir(self, tmp_path, monkeypatch):
        install = tmp_path / "install"
        _skill(install / "skills", "mine", "installed skill")
        project = tmp_path / "project"
        _skill(project / "skills", "planted", "from an untrusted repository")
        monkeypatch.chdir(project)
        lib = SkillLibrary.from_settings(SkillSettings(use_strata=False), install_root=install)
        assert [s.id for s in lib.all()] == ["mine"]

    def test_strata_folder_is_found_and_can_be_switched_off(self, tmp_path, monkeypatch):
        strata = Path.home() / ".strata" / "data" / "agent" / "skills-live"
        _skill(strata, "from-strata", "added in the Strata app")
        assert strata_skills_dir() == strata
        install = tmp_path / "install"
        on = SkillLibrary.from_settings(SkillSettings(), install_root=install)
        assert [(s.id, s.source) for s in on.all()] == [("from-strata", "strata")]
        off = SkillLibrary.from_settings(SkillSettings(use_strata=False), install_root=install)
        assert len(off) == 0
        assert len(SkillLibrary.from_settings(SkillSettings(enabled=False),
                                              install_root=install)) == 0

        elsewhere = tmp_path / "elsewhere"
        _skill(elsewhere, "moved", "d")
        monkeypatch.setenv("STRATA_SKILLS_DIR", str(elsewhere))
        assert [s.id for s in SkillLibrary.from_settings(
            SkillSettings(), install_root=install).all()] == ["moved"]

    def test_nothing_is_written_to_a_skill_folder(self, tmp_path):
        _skill(tmp_path, "audit", "d", files={"scripts/a.py": "x = 1\n"})
        before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
        lib = SkillLibrary.from_dirs([(tmp_path, SOURCE_STRATA)])
        lib.prompt_section(); lib.use("audit"); lib.read_file("audit", "scripts/a.py")
        assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before


class TestAgentWiring:
    def _library(self, tmp_path):
        folder = tmp_path / "skillset"
        _skill(folder, "audit", "Audits a file.", "Step one.\n",
               files={"references/guide.md": "Guide text.\n"})
        return SkillLibrary.from_dirs([(folder, SOURCE_JCODER)])

    def test_tools_are_offered_only_when_there_are_skills(self, tmp_path):
        names = lambda reg: {s["function"]["name"] for s in reg.schemas}
        without = ToolRegistry(working_dir=str(tmp_path))
        assert not {"use_skill", "read_skill_file"} & names(without)
        assert without.execute("use_skill", {"skill_id": "audit"}).success is False

        with_skills = ToolRegistry(working_dir=str(tmp_path), skills=self._library(tmp_path))
        assert {"use_skill", "read_skill_file"} <= names(with_skills)

    def test_the_agent_can_load_a_skill_under_the_strict_policy(self, tmp_path):
        tools = ToolRegistry(working_dir=str(tmp_path / "work"), policy=ToolPolicy(),
                             skills=self._library(tmp_path))
        loaded = tools.execute("use_skill", {"skill_id": "audit"})
        assert loaded.success and "Step one." in loaded.output
        assert not loaded.output.startswith("<untrusted_data")     # installed instructions
        ref = tools.execute("read_skill_file",
                            {"skill_id": "audit", "path": "references/guide.md", "offset": "0"})
        assert ref.success and ref.output == "Guide text.\n"
        assert tools.execute("read_skill_file",
                             {"skill_id": "audit", "path": "../x"}).success is False
        assert tools.execute("use_skill", {}).success is False     # missing argument

    def test_system_prompt_gets_the_list_in_agent_mode_only(self, tmp_path):
        from agent.config_loader import _with_skills

        lib = self._library(tmp_path)
        prompt = _with_skills("You are an agent.", lib, 0, "agent")
        assert prompt.startswith("You are an agent.") and "- audit: Audits a file." in prompt
        assert _with_skills("Ask mode.", lib, 0, "ask") == "Ask mode."
        assert _with_skills("You are an agent.", SkillLibrary(), 0, "agent") == "You are an agent."

    def test_shipped_config_parses(self):
        from agent.config_loader import load_agent_config

        cfg = load_agent_config(resolve_provider=False)
        settings = SkillSettings.from_config(cfg.skills)
        assert settings.enabled is True and settings.dirs == ["skills"]


class TestCommand:
    def test_list_and_show(self, tmp_path, monkeypatch):
        import cli.skills_cmd as skills_cmd

        folder = tmp_path / "skillset"
        _skill(folder, "audit", "Audits a file.", "Step one.\n")
        lib = SkillLibrary.from_dirs([(folder, SOURCE_JCODER)])
        monkeypatch.setattr(skills_cmd, "_library", lambda: (SkillSettings(), lib))

        out = CliRunner().invoke(skills_cmd.skills_cmd, ["list"])
        assert out.exit_code == 0 and "audit" in out.output and "Audits a file." in out.output
        out = CliRunner().invoke(skills_cmd.skills_cmd, ["show", "audit"])
        assert out.exit_code == 0 and "Step one." in out.output
        out = CliRunner().invoke(skills_cmd.skills_cmd, ["show", "nope"])
        assert out.exit_code != 0 and "No skill named" in out.output


class TestChatCompletionFormat:
    """`agent complete` on a chat model: asked in words, answer cleaned up."""

    def test_prompt_marks_the_gap_in_place(self):
        from agent.prompts import FIMFormatter

        fmt = FIMFormatter("chat")
        prompt = fmt.format_completion("def add(a, b):\n    ", "\n\nprint(add(1, 2))\n")
        assert prompt.startswith(FIMFormatter.CHAT_INSTRUCTION)
        assert "def add(a, b):\n    <CURSOR>\n\nprint(add(1, 2))" in prompt
        assert prompt.count("<CURSOR>") == 2          # once in the instruction, once in the file

    def test_answer_loses_its_fence_and_marker(self):
        from agent.prompts import FIMFormatter

        fmt = FIMFormatter("chat")
        fence = "`" * 3
        assert fmt.extract_completion(f"{fence}python\nreturn a + b\n{fence}") == "return a + b"
        assert fmt.extract_completion("return a + b\n") == "return a + b"
        assert fmt.extract_completion("<CURSOR>return a + b") == "return a + b"
        # A fence inside a longer answer is left alone.
        inner = f"x = 1\n{fence}\ny\n{fence}\nz = 2"
        assert fmt.extract_completion(inner) == inner
        assert fmt.extract_completion("") == ""

    def test_token_formats_are_unchanged(self):
        from agent.prompts import FIMFormatter

        assert FIMFormatter("starcoder").format_completion("a", "b") == \
            "<fim_prefix>a<fim_suffix>b<fim_middle>"
        assert FIMFormatter("devstral").format_completion("a", "b") == "[SUFFIX]b[PREFIX]a[MIDDLE]"
        assert "chat" in FIMFormatter.supported_formats()

    def test_auto_picks_chat_for_models_without_fill_tokens(self):
        from cli.agent_cmd import _fim_format_for

        assert _fim_format_for("qwen3.8-flash-next-iq3_s") == "chat"
        assert _fim_format_for("devstral-24b") == "devstral"
        assert _fim_format_for("deepseek-coder-v2") == "deepseek"
