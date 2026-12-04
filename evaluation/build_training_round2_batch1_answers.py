"""Build expert answer JSON for training_round2_batch1.md.

The markdown file is kept as the source of question text. This script maps each
question id to a self-contained Python answer and writes the JSON array expected
by the batch prompt.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "training_round2_batch1.md"
OUTPUT = ROOT / "training_round2_batch1_answers.json"


ANSWERS: dict[str, str] = {
    "train_151": r'''
import html
import json
from typing import Any


def parse_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract every valid top-level JSON object embedded in arbitrary text.

    The scanner intentionally starts decoding only at ``{`` characters. That
    lets arrays, strings, numbers, and other JSON values be ignored while still
    allowing nested objects, escaped quotes, unicode escapes, and markdown code
    fences to pass through untouched. ``json.JSONDecoder.raw_decode`` is used as
    the streaming primitive: it can decode a value from an offset inside a
    larger buffer without requiring the surrounding text to be JSON.
    """

    if not isinstance(text, str) or not text:
        return []

    decoder = json.JSONDecoder()
    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    def canonical(value: dict[str, Any]) -> str:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    def scan(buffer: str) -> None:
        index = 0
        length = len(buffer)
        while index < length:
            start = buffer.find("{", index)
            if start < 0:
                break

            try:
                value, end = decoder.raw_decode(buffer, start)
            except json.JSONDecodeError:
                index = start + 1
                continue

            if isinstance(value, dict):
                marker = canonical(value)
                if marker not in seen:
                    seen.add(marker)
                    results.append(value)
                index = max(end, start + 1)
            else:
                index = max(end, start + 1)

    scan(text)

    # Logs and HTML pages often contain entity-escaped JSON. A second pass over
    # the unescaped form catches {"a":1} written as {&quot;a&quot;:1} without requiring
    # special cases in the main scanner.
    unescaped = html.unescape(text)
    if unescaped != text:
        scan(unescaped)

    return results


__all__ = ["parse_json_objects"]
''',
    "train_152": r'''
import ast
import html
import json
import re
from typing import Any, Iterable


def extract_json_from_llm_response(response: str) -> list[dict[str, Any]]:
    """Extract successfully parsed JSON objects from noisy LLM output.

    Handles prose, markdown code fences, XML-ish thinking tags, entity escaped
    JSON, partial/truncated objects, and common JSON/Python syntax mistakes.
    Malformed candidates are skipped unless they can be repaired into a dict.
    """

    if not isinstance(response, str) or not response.strip():
        return []

    decoder = json.JSONDecoder()
    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(value: Any) -> None:
        if not isinstance(value, dict):
            return
        marker = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        if marker not in seen:
            seen.add(marker)
            results.append(value)

    def strip_thinking(text: str) -> str:
        patterns = [
            r"<think\b[^>]*>.*?</think>",
            r"<thinking\b[^>]*>.*?</thinking>",
            r"<analysis\b[^>]*>.*?</analysis>",
        ]
        for pattern in patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE | re.DOTALL)
        return text

    def strip_json_comments(text: str) -> str:
        out: list[str] = []
        i = 0
        in_string = False
        quote = ""
        escape = False
        while i < len(text):
            ch = text[i]
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if in_string:
                out.append(ch)
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    in_string = False
                i += 1
                continue
            if ch in "\"'":
                in_string = True
                quote = ch
                out.append(ch)
                i += 1
                continue
            if ch == "/" and nxt == "/":
                i = text.find("\n", i)
                if i < 0:
                    break
                out.append("\n")
                i += 1
                continue
            if ch == "/" and nxt == "*":
                end = text.find("*/", i + 2)
                i = len(text) if end < 0 else end + 2
                continue
            out.append(ch)
            i += 1
        return "".join(out)

    def balance_candidate(candidate: str) -> str:
        stack: list[str] = []
        in_string = False
        quote = ""
        escape = False
        for ch in candidate:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    in_string = False
                continue
            if ch in "\"'":
                in_string = True
                quote = ch
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if stack and stack[-1] == ch:
                    stack.pop()
                else:
                    return candidate
        return candidate + "".join(reversed(stack))

    def repair(candidate: str) -> str:
        text = html.unescape(candidate).strip()
        text = strip_json_comments(text)
        text = re.sub(r",\s*([}\]])", r"\1", text)
        text = re.sub(r"\bTrue\b", "true", text)
        text = re.sub(r"\bFalse\b", "false", text)
        text = re.sub(r"\bNone\b", "null", text)
        text = re.sub(r"([,{]\s*)([A-Za-z_][\w-]*)(\s*:)", r'\1"\2"\3', text)
        return balance_candidate(text)

    def parse_candidate(candidate: str) -> None:
        if not candidate or "{" not in candidate:
            return
        variants = [candidate, repair(candidate)]
        for variant in variants:
            try:
                add(json.loads(variant))
                return
            except Exception:
                pass
            try:
                value = ast.literal_eval(variant)
                add(value)
                return
            except Exception:
                pass

    def fenced_blocks(text: str) -> Iterable[str]:
        fence = re.compile(r"```[ \t]*([A-Za-z0-9_-]+)?[^\n]*\n(.*?)```", re.DOTALL)
        for match in fence.finditer(text):
            lang = (match.group(1) or "").lower()
            body = match.group(2)
            if lang in {"", "json", "jsonc", "javascript", "js", "python"} or "{" in body:
                yield body

    def balanced_object_slices(text: str) -> Iterable[str]:
        start: int | None = None
        depth = 0
        in_string = False
        quote = ""
        escape = False
        for i, ch in enumerate(text):
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    in_string = False
                continue
            if ch in "\"'":
                in_string = True
                quote = ch
            elif ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}" and depth:
                depth -= 1
                if depth == 0 and start is not None:
                    yield text[start : i + 1]
                    start = None
        if start is not None:
            yield text[start:]

    cleaned = strip_thinking(response)
    candidates = [cleaned, html.unescape(cleaned)]
    candidates.extend(fenced_blocks(cleaned))
    for source in list(candidates):
        candidates.extend(balanced_object_slices(source))

    for source in candidates:
        index = 0
        while index < len(source):
            start = source.find("{", index)
            if start < 0:
                break
            try:
                value, end = decoder.raw_decode(source, start)
                add(value)
                index = max(end, start + 1)
            except json.JSONDecodeError:
                parse_candidate(source[start:])
                index = start + 1

    return results


__all__ = ["extract_json_from_llm_response"]
''',
    "train_153": r'''
import json
from typing import Any


class StreamingJsonExtractor:
    """Incrementally extract JSON objects from arbitrary streaming text."""

    def __init__(self, max_buffer_size: int = 1_000_000) -> None:
        if max_buffer_size < 1024:
            raise ValueError("max_buffer_size must be at least 1024 bytes")
        self.decoder = json.JSONDecoder()
        self.buffer = ""
        self.max_buffer_size = max_buffer_size

    def feed(self, chunk: str) -> list[dict[str, Any]]:
        """Append a text chunk and return every complete object now parseable."""

        if chunk is None:
            return []
        if not isinstance(chunk, str):
            chunk = str(chunk)
        self.buffer += chunk
        if len(self.buffer) > self.max_buffer_size:
            keep_from = max(self.buffer.rfind("{"), len(self.buffer) - self.max_buffer_size)
            self.buffer = self.buffer[keep_from:]
        return self._drain(final=False)

    def flush(self) -> list[dict[str, Any]]:
        """Parse any final complete objects and drop unparseable remainder."""

        objects = self._drain(final=True)
        self.buffer = ""
        return objects

    def _drain(self, final: bool) -> list[dict[str, Any]]:
        objects: list[dict[str, Any]] = []

        while self.buffer:
            start = self.buffer.find("{")
            if start < 0:
                self.buffer = "" if final else self.buffer[-16:]
                break
            if start:
                self.buffer = self.buffer[start:]

            try:
                value, end = self.decoder.raw_decode(self.buffer)
            except json.JSONDecodeError as exc:
                if not final and self._looks_incomplete(exc):
                    break
                if not final and self._has_open_object(self.buffer):
                    break
                self.buffer = self.buffer[1:]
                continue

            if isinstance(value, dict):
                objects.append(value)
            self.buffer = self.buffer[end:]

        return objects

    @staticmethod
    def _looks_incomplete(exc: json.JSONDecodeError) -> bool:
        message = exc.msg.lower()
        return (
            exc.pos >= max(exc.doc and len(exc.doc) - 2, 0)
            or "unterminated string" in message
            or "expecting property name" in message
            or "expecting value" in message
            or "expecting ',' delimiter" in message
        )

    @staticmethod
    def _has_open_object(text: str) -> bool:
        depth = 0
        in_string = False
        escape = False
        for ch in text:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
        return depth > 0 or in_string


__all__ = ["StreamingJsonExtractor"]
''',
    "train_154": r'''
import ast
import json
import math
import re
from pathlib import Path
from typing import Any


def parse_jsonl_robust(file_path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read a tolerant JSONL file and return ``(valid_objects, error_lines)``."""

    path = Path(file_path)
    valid: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    def normalize(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {str(k): normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        return value

    def strip_inline_comment(line: str) -> str:
        out: list[str] = []
        in_string = False
        quote = ""
        escape = False
        for i, ch in enumerate(line):
            if in_string:
                out.append(ch)
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    in_string = False
                continue
            if ch in "\"'":
                in_string = True
                quote = ch
                out.append(ch)
                continue
            if ch == "#":
                break
            out.append(ch)
        return "".join(out)

    def repair(line: str) -> str:
        line = strip_inline_comment(line).strip()
        if line.endswith(","):
            line = line[:-1].rstrip()
        line = re.sub(r",\s*([}\]])", r"\1", line)
        line = re.sub(r"\bNaN\b|\bInfinity\b|\b-Infinity\b", "None", line)
        return line

    def parse_line(line: str) -> Any:
        candidates = [line.strip(), repair(line)]
        last_error: Exception | None = None
        for candidate in candidates:
            if not candidate:
                continue
            try:
                return json.loads(candidate)
            except Exception as exc:
                last_error = exc
            try:
                py_candidate = candidate
                py_candidate = re.sub(r"\btrue\b", "True", py_candidate, flags=re.I)
                py_candidate = re.sub(r"\bfalse\b", "False", py_candidate, flags=re.I)
                py_candidate = re.sub(r"\bnull\b", "None", py_candidate, flags=re.I)
                py_candidate = re.sub(r"\bNaN\b|\bInfinity\b|\b-Infinity\b", "None", py_candidate)
                return ast.literal_eval(py_candidate)
            except Exception as exc:
                last_error = exc
        raise ValueError(str(last_error or "empty line"))

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                parsed = normalize(parse_line(line))
                if isinstance(parsed, dict):
                    valid.append(parsed)
                else:
                    raise TypeError(f"expected object, got {type(parsed).__name__}")
            except Exception as exc:
                errors.append({"line": line_number, "text": raw_line.rstrip("\n"), "error": str(exc)})

    return valid, errors


__all__ = ["parse_jsonl_robust"]
''',
    "train_155": r'''
import ast
import json
import re
from typing import Any


def validate_and_repair_json(text: str) -> tuple[dict[str, Any], list[str]]:
    """Repair common JSON mistakes and return ``(dict, repairs_made)``."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("input must be a non-empty string")

    repairs: list[str] = []

    def try_json(candidate: str) -> dict[str, Any] | None:
        try:
            value = json.loads(candidate)
        except Exception:
            return None
        if not isinstance(value, dict):
            raise ValueError(f"top-level JSON value must be object, got {type(value).__name__}")
        return value

    original = text.strip()
    parsed = try_json(original)
    if parsed is not None:
        return parsed, repairs

    candidate = original
    if candidate.startswith("```"):
        match = re.search(r"```[^\n]*\n(.*?)```", candidate, flags=re.DOTALL)
        if match:
            candidate = match.group(1).strip()
            repairs.append("extracted markdown code block")

    no_trailing = re.sub(r",\s*([}\]])", r"\1", candidate)
    if no_trailing != candidate:
        candidate = no_trailing
        repairs.append("removed trailing commas")

    python_literals = {
        r"\bTrue\b": "true",
        r"\bFalse\b": "false",
        r"\bNone\b": "null",
    }
    for pattern, replacement in python_literals.items():
        updated = re.sub(pattern, replacement, candidate)
        if updated != candidate:
            candidate = updated
            repairs.append(f"converted {pattern.strip('\\b')} literal")

    quoted_keys = re.sub(r"([,{]\s*)([A-Za-z_][A-Za-z0-9_-]*)(\s*:)", r'\1"\2"\3', candidate)
    if quoted_keys != candidate:
        candidate = quoted_keys
        repairs.append("quoted unquoted object keys")

    single_to_double = _convert_single_quoted_strings(candidate)
    if single_to_double != candidate:
        candidate = single_to_double
        repairs.append("converted single-quoted strings")

    balanced = _balance_json(candidate)
    if balanced != candidate:
        candidate = balanced
        repairs.append("added missing closing braces/brackets")

    parsed = try_json(candidate)
    if parsed is not None:
        return parsed, repairs

    # Last chance: Python literal evaluation handles some quote combinations
    # that are hard to repair safely with regex alone.
    py_candidate = candidate
    py_candidate = re.sub(r"\btrue\b", "True", py_candidate, flags=re.I)
    py_candidate = re.sub(r"\bfalse\b", "False", py_candidate, flags=re.I)
    py_candidate = re.sub(r"\bnull\b", "None", py_candidate, flags=re.I)
    try:
        value = ast.literal_eval(py_candidate)
    except Exception as exc:
        raise ValueError(f"unfixable JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"top-level JSON value must be object, got {type(value).__name__}")
    repairs.append("parsed as Python literal")
    return value, repairs


def _balance_json(text: str) -> str:
    stack: list[str] = []
    in_string = False
    escape = False
    quote = ""
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                in_string = False
            continue
        if ch in "\"'":
            in_string = True
            quote = ch
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack[-1] != ch:
                return text
            stack.pop()
    if in_string:
        return text
    return text + "".join(reversed(stack))


def _convert_single_quoted_strings(text: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] != "'":
            out.append(text[i])
            i += 1
            continue
        i += 1
        value: list[str] = []
        escape = False
        while i < len(text):
            ch = text[i]
            if escape:
                value.append(ch)
                escape = False
            elif ch == "\\":
                escape = True
                value.append(ch)
            elif ch == "'":
                break
            else:
                value.append(ch)
            i += 1
        if i >= len(text):
            out.append("'" + "".join(value))
            break
        out.append(json.dumps("".join(value)))
        i += 1
    return "".join(out)


__all__ = ["validate_and_repair_json"]
''',
    "train_156": r'''
from __future__ import annotations

from typing import Any


def json_diff(obj_a: Any, obj_b: Any) -> dict[str, dict[str, Any]]:
    """Return a structured diff for JSON-compatible values."""

    diff: dict[str, dict[str, Any]] = {"added": {}, "removed": {}, "changed": {}}

    def join(path: str, part: str | int) -> str:
        if path == "":
            return str(part)
        return f"{path}.{part}"

    def walk(a: Any, b: Any, path: str) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            keys_a = set(a)
            keys_b = set(b)
            for key in sorted(keys_b - keys_a, key=str):
                diff["added"][join(path, key)] = b[key]
            for key in sorted(keys_a - keys_b, key=str):
                diff["removed"][join(path, key)] = a[key]
            for key in sorted(keys_a & keys_b, key=str):
                walk(a[key], b[key], join(path, key))
            return

        if isinstance(a, list) and isinstance(b, list):
            common = min(len(a), len(b))
            for index in range(common):
                walk(a[index], b[index], join(path, index))
            for index in range(common, len(b)):
                diff["added"][join(path, index)] = b[index]
            for index in range(common, len(a)):
                diff["removed"][join(path, index)] = a[index]
            return

        if a != b:
            diff["changed"][path or "$"] = (a, b)

    walk(obj_a, obj_b, "")
    return diff


__all__ = ["json_diff"]
''',
    "train_157": r'''
import datetime as _dt
import re
from typing import Any, Callable


def extract_structured_data(
    text: str,
    schema: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, float], list[str]]:
    """Extract typed fields from natural language, tables, and key-value text.

    ``schema`` may map field names to a type (``"int"``, ``int``, ``"email"``)
    or a dict such as ``{"type": "float", "aliases": ["cost"], "regex": ...}``.
    The function is deterministic and uses only regex/text heuristics.
    """

    if not isinstance(text, str):
        text = "" if text is None else str(text)

    specs = {name: _normalize_spec(name, spec) for name, spec in schema.items()}
    candidates = _collect_candidates(text, specs)
    extracted: dict[str, Any] = {}
    confidence: dict[str, float] = {}

    for field, spec in specs.items():
        best_value: Any = None
        best_score = 0.0
        for raw, source_score in candidates.get(field, []):
            value = _coerce_value(raw, spec["type"])
            if value is _MISSING:
                continue
            score = min(1.0, source_score + _type_confidence(raw, value, spec["type"]))
            if score > best_score:
                best_value = value
                best_score = score
        if best_score:
            extracted[field] = best_value
            confidence[field] = round(best_score, 3)

    missing = [field for field in specs if field not in extracted]
    return extracted, confidence, missing


_MISSING = object()


def _normalize_spec(name: str, spec: Any) -> dict[str, Any]:
    if isinstance(spec, dict):
        normalized = dict(spec)
    else:
        normalized = {"type": spec}
    normalized.setdefault("type", "str")
    aliases = list(normalized.get("aliases", []))
    aliases.extend({name, name.replace("_", " "), name.replace("_", "-")})
    normalized["aliases"] = sorted({str(alias).lower() for alias in aliases}, key=len, reverse=True)
    return normalized


def _collect_candidates(text: str, specs: dict[str, dict[str, Any]]) -> dict[str, list[tuple[str, float]]]:
    candidates: dict[str, list[tuple[str, float]]] = {field: [] for field in specs}
    lines = [line.rstrip() for line in text.splitlines()]
    lowered = text.lower()

    for field, spec in specs.items():
        if spec.get("regex"):
            for match in re.finditer(str(spec["regex"]), text, flags=re.IGNORECASE | re.MULTILINE):
                value = match.group(1) if match.groups() else match.group(0)
                candidates[field].append((value.strip(), 0.72))

        for alias in spec["aliases"]:
            pattern = rf"\b{re.escape(alias)}\b\s*(?:=|:|-|is|was)?\s*([^\n,;|]+)"
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                candidates[field].append((match.group(1).strip(), 0.55))

        if spec["type"] in {"email", "url", "date", "bool", bool, int, float, "int", "float"}:
            for value in _global_type_matches(text, spec["type"]):
                window_start = max(0, lowered.find(str(value).lower()) - 40)
                window = lowered[window_start : window_start + 100]
                alias_bonus = 0.15 if any(alias in window for alias in spec["aliases"]) else 0.0
                candidates[field].append((str(value), 0.25 + alias_bonus))

    for table in _markdown_tables(lines):
        headers = [header.lower().strip() for header in table[0]]
        for row in table[1:]:
            for field, spec in specs.items():
                for alias in spec["aliases"]:
                    if alias in headers:
                        idx = headers.index(alias)
                        if idx < len(row):
                            candidates[field].append((row[idx].strip(), 0.75))

    return candidates


def _markdown_tables(lines: list[str]) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    i = 0
    while i < len(lines) - 1:
        if "|" not in lines[i] or not re.match(r"^\s*\|?[\s:-]+\|[\s|:-]*$", lines[i + 1]):
            i += 1
            continue
        rows: list[list[str]] = [_split_pipe_row(lines[i])]
        i += 2
        while i < len(lines) and "|" in lines[i]:
            rows.append(_split_pipe_row(lines[i]))
            i += 1
        if len(rows) > 1:
            tables.append(rows)
    return tables


def _split_pipe_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _global_type_matches(text: str, expected_type: Any) -> list[str]:
    patterns = {
        "email": r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        "url": r"https?://[^\s,;]+",
        "date": r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        "int": r"(?<![\w.])-?\d+(?![\w.])",
        "float": r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])",
    }
    key = _type_name(expected_type)
    if key == "bool":
        return re.findall(r"\b(?:true|false|yes|no|enabled|disabled)\b", text, flags=re.I)
    pattern = patterns.get(key)
    return re.findall(pattern, text, flags=re.I) if pattern else []


def _coerce_value(raw: str, expected_type: Any) -> Any:
    value = raw.strip().strip("`*_")
    key = _type_name(expected_type)
    try:
        if key == "str":
            return value
        if key == "int":
            return int(re.search(r"-?\d+", value).group(0))  # type: ignore[union-attr]
        if key == "float":
            return float(re.search(r"-?\d+(?:\.\d+)?", value).group(0))  # type: ignore[union-attr]
        if key == "bool":
            lowered = value.lower()
            if lowered in {"true", "yes", "y", "1", "enabled", "on"}:
                return True
            if lowered in {"false", "no", "n", "0", "disabled", "off"}:
                return False
            return _MISSING
        if key == "date":
            return _parse_date(value)
        if key == "email":
            match = re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", value, flags=re.I)
            return match.group(0) if match else _MISSING
    except Exception:
        return _MISSING
    return value


def _parse_date(value: str) -> str:
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y"):
        try:
            return _dt.datetime.strptime(value[:10], fmt).date().isoformat()
        except ValueError:
            pass
    return _MISSING


def _type_name(expected_type: Any) -> str:
    if isinstance(expected_type, str):
        return expected_type.lower()
    if expected_type is int:
        return "int"
    if expected_type is float:
        return "float"
    if expected_type is bool:
        return "bool"
    return "str"


def _type_confidence(raw: str, value: Any, expected_type: Any) -> float:
    key = _type_name(expected_type)
    if key == "str":
        return 0.2 if raw else 0.0
    return 0.35 if value is not _MISSING else 0.0


__all__ = ["extract_structured_data"]
''',
    "train_158": r'''
import copy
from typing import Any


def merge_json_configs(
    base: dict[str, Any],
    override: dict[str, Any],
    strategy: str = "deep",
) -> dict[str, Any]:
    """Merge two JSON-style config dictionaries without mutating either input."""

    if not isinstance(base, dict):
        raise TypeError("base must be a dict")
    if not isinstance(override, dict):
        raise TypeError("override must be a dict")
    if strategy not in {"deep", "shallow", "replace"}:
        raise ValueError("strategy must be one of: deep, shallow, replace")

    if strategy == "replace":
        return copy.deepcopy(override)

    if strategy == "shallow":
        merged = copy.deepcopy(base)
        for key, value in override.items():
            merged[key] = copy.deepcopy(value)
        return merged

    return _deep_merge(base, override)


def _deep_merge(left: Any, right: Any) -> Any:
    if isinstance(left, dict) and isinstance(right, dict):
        merged = copy.deepcopy(left)
        for key, value in right.items():
            if key in merged:
                merged[key] = _deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    if isinstance(left, list) and isinstance(right, list):
        return copy.deepcopy(left) + copy.deepcopy(right)
    return copy.deepcopy(right)


__all__ = ["merge_json_configs"]
''',
    "train_159": r'''
from __future__ import annotations

from typing import Any


def flatten_json(nested_dict: dict[str, Any], separator: str = ".") -> dict[str, Any]:
    """Flatten nested dict/list structures using path segments.

    Dict keys are escaped so keys containing the separator still round-trip.
    Lists use integer path segments such as ``items.0.name``.
    """

    if not isinstance(nested_dict, dict):
        raise TypeError("flatten_json expects a dict")
    flat: dict[str, Any] = {}

    def escape(segment: Any) -> str:
        text = str(segment).replace("\\", "\\\\")
        return text.replace(separator, "\\" + separator)

    def walk(value: Any, path: list[str]) -> None:
        key = separator.join(path)
        if isinstance(value, dict):
            if not value:
                flat[key] = {}
            for child_key, child_value in value.items():
                walk(child_value, path + [escape(child_key)])
            return
        if isinstance(value, list):
            if not value:
                flat[key] = []
            for index, child_value in enumerate(value):
                walk(child_value, path + [str(index)])
            return
        flat[key] = value

    for key, value in nested_dict.items():
        walk(value, [escape(key)])
    return flat


def unflatten_json(flat_dict: dict[str, Any], separator: str = ".") -> dict[str, Any]:
    """Rebuild a nested dict/list structure from ``flatten_json`` output."""

    if not isinstance(flat_dict, dict):
        raise TypeError("unflatten_json expects a dict")

    root: dict[str, Any] = {}

    for flat_key, value in flat_dict.items():
        parts = _split_path(str(flat_key), separator)
        if not parts:
            continue
        _assign(root, parts, value)

    return root


def _split_path(path: str, separator: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    escape = False
    i = 0
    while i < len(path):
        ch = path[i]
        if escape:
            current.append(ch)
            escape = False
        elif ch == "\\":
            escape = True
        elif path.startswith(separator, i):
            parts.append("".join(current))
            current = []
            i += len(separator) - 1
        else:
            current.append(ch)
        i += 1
    parts.append("".join(current))
    return parts


def _container_for(next_part: str) -> Any:
    return [] if next_part.isdigit() else {}


def _assign(root: dict[str, Any], parts: list[str], value: Any) -> None:
    current: Any = root
    for index, part in enumerate(parts):
        is_last = index == len(parts) - 1
        next_value = value if is_last else _container_for(parts[index + 1])

        if isinstance(current, dict):
            if is_last:
                current[part] = value
            else:
                existing = current.get(part)
                if not isinstance(existing, (dict, list)):
                    current[part] = next_value
                current = current[part]
            continue

        if isinstance(current, list):
            if not part.isdigit():
                raise ValueError(f"list path segment must be integer, got {part!r}")
            list_index = int(part)
            while len(current) <= list_index:
                current.append(None)
            if is_last:
                current[list_index] = value
            else:
                if not isinstance(current[list_index], (dict, list)):
                    current[list_index] = next_value
                current = current[list_index]
            continue

        raise ValueError(f"cannot assign through scalar at {'.'.join(parts[:index])}")


__all__ = ["flatten_json", "unflatten_json"]
''',
    "train_160": r'''
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TypedSection:
    type: str
    content: str
    language: str | None = None


def parse_mixed_format_response(text: str) -> list[TypedSection]:
    """Split mixed LLM output into code, JSON, YAML, and plain text sections."""

    if not isinstance(text, str) or not text:
        return []

    sections: list[TypedSection] = []
    cursor = 0
    for block in _iter_fenced_blocks(text):
        if block["start"] > cursor:
            _append_non_code(sections, text[cursor : block["start"]])
        language = block["language"]
        content = block["content"].strip("\n")
        kind = "code"
        if language in {"json", "jsonc"} and _looks_json(content):
            kind = "json"
        elif language in {"yaml", "yml"}:
            kind = "yaml"
        sections.append(TypedSection(kind, content, language or None))
        cursor = block["end"]

    if cursor < len(text):
        _append_non_code(sections, text[cursor:])

    return _merge_adjacent_text(sections)


def _iter_fenced_blocks(text: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    pattern = re.compile(r"(?m)^([`~]{3,})([^\n`]*)\n")
    pos = 0
    while True:
        match = pattern.search(text, pos)
        if not match:
            break
        fence = match.group(1)
        marker = fence[0]
        min_len = len(fence)
        language = match.group(2).strip().split(maxsplit=1)[0].lower()
        close_pattern = re.compile(rf"(?m)^{re.escape(marker)}{{{min_len},}}\s*$")
        close = close_pattern.search(text, match.end())
        if not close:
            pos = match.end()
            continue
        blocks.append(
            {
                "start": match.start(),
                "end": close.end(),
                "language": language,
                "content": text[match.end() : close.start()],
            }
        )
        pos = close.end()
    return blocks


def _append_non_code(sections: list[TypedSection], chunk: str) -> None:
    if not chunk or not chunk.strip():
        return
    cursor = 0
    for start, end, value in _json_object_spans(chunk):
        if start > cursor:
            _append_text_or_yaml(sections, chunk[cursor:start])
        sections.append(TypedSection("json", value, None))
        cursor = end
    if cursor < len(chunk):
        _append_text_or_yaml(sections, chunk[cursor:])


def _json_object_spans(text: str) -> list[tuple[int, int, str]]:
    decoder = json.JSONDecoder()
    spans: list[tuple[int, int, str]] = []
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict):
            spans.append((start, end, text[start:end]))
        index = max(end, start + 1)
    return spans


def _append_text_or_yaml(sections: list[TypedSection], chunk: str) -> None:
    stripped = chunk.strip("\n")
    if not stripped.strip():
        return
    for part in _split_yaml_like_blocks(stripped):
        kind = "yaml" if _looks_yaml(part) else "text"
        sections.append(TypedSection(kind, part.strip(), None))


def _split_yaml_like_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    yaml_mode = False
    for line in text.splitlines():
        is_yaml = bool(re.match(r"^\s*[\w.-]+\s*:\s*.+$", line) or re.match(r"^\s*-\s+\w", line))
        if current and is_yaml != yaml_mode:
            blocks.append("\n".join(current))
            current = []
        current.append(line)
        yaml_mode = is_yaml
    if current:
        blocks.append("\n".join(current))
    return blocks


def _looks_json(content: str) -> bool:
    try:
        return isinstance(json.loads(content), (dict, list))
    except Exception:
        return content.strip().startswith(("{", "["))


def _looks_yaml(content: str) -> bool:
    lines = [line for line in content.splitlines() if line.strip()]
    if not lines:
        return False
    matches = sum(bool(re.match(r"^\s*(?:-\s+)?[\w.-]+\s*:", line)) for line in lines)
    return matches >= max(1, len(lines) // 2)


def _merge_adjacent_text(sections: list[TypedSection]) -> list[TypedSection]:
    merged: list[TypedSection] = []
    for section in sections:
        if merged and section.type == "text" and merged[-1].type == "text":
            merged[-1] = TypedSection("text", merged[-1].content + "\n" + section.content, None)
        else:
            merged.append(section)
    return merged


__all__ = ["TypedSection", "parse_mixed_format_response"]
''',
    "train_161": r'''
import operator
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class _Token:
    kind: str
    value: Any = None


class JsonPathQuery:
    """Small JSONPath-like evaluator for dict/list JSON data."""

    _OPS = {
        "==": operator.eq,
        "!=": operator.ne,
        "<=": operator.le,
        ">=": operator.ge,
        "<": operator.lt,
        ">": operator.gt,
    }

    def query(self, data: Any, path: str) -> list[Any]:
        tokens = self._parse(path)
        current = [data]
        for token in tokens:
            if token.kind == "child":
                current = self._child(current, token.value)
            elif token.kind == "wildcard":
                current = self._wildcard(current)
            elif token.kind == "index":
                current = self._index(current, token.value)
            elif token.kind == "slice":
                current = self._slice(current, token.value)
            elif token.kind == "recursive":
                current = self._recursive(current, token.value)
            elif token.kind == "filter":
                current = self._filter(current, token.value)
            else:
                raise ValueError(f"unsupported token {token.kind!r}")
        return current

    def _parse(self, path: str) -> list[_Token]:
        if not isinstance(path, str) or not path:
            raise ValueError("path must be a non-empty string")
        if path.startswith("$"):
            path = path[1:]

        tokens: list[_Token] = []
        i = 0
        while i < len(path):
            if path.startswith("..", i):
                i += 2
                if i < len(path) and path[i] == "*":
                    tokens.append(_Token("recursive", "*"))
                    i += 1
                else:
                    name, i = self._read_name(path, i)
                    if not name:
                        raise ValueError("recursive descent requires a name or *")
                    tokens.append(_Token("recursive", name))
                continue

            if path[i] == ".":
                i += 1
                if i < len(path) and path[i] == "*":
                    tokens.append(_Token("wildcard"))
                    i += 1
                else:
                    name, i = self._read_name(path, i)
                    if not name:
                        raise ValueError("empty child segment")
                    tokens.append(_Token("child", name))
                continue

            if path[i] == "[":
                inner, i = self._read_bracket(path, i)
                tokens.append(self._bracket_token(inner.strip()))
                continue

            name, i = self._read_name(path, i)
            if name:
                tokens.append(_Token("child", name))
            else:
                raise ValueError(f"unexpected character {path[i]!r} at {i}")
        return tokens

    @staticmethod
    def _read_name(path: str, start: int) -> tuple[str, int]:
        i = start
        while i < len(path) and path[i] not in ".[":
            i += 1
        return path[start:i], i

    @staticmethod
    def _read_bracket(path: str, start: int) -> tuple[str, int]:
        depth = 0
        quote = ""
        escape = False
        for i in range(start, len(path)):
            ch = path[i]
            if quote:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    quote = ""
                continue
            if ch in "\"'":
                quote = ch
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return path[start + 1 : i], i + 1
        raise ValueError("unclosed bracket expression")

    def _bracket_token(self, inner: str) -> _Token:
        if inner == "*":
            return _Token("wildcard")
        if inner.startswith("?(") and inner.endswith(")"):
            return _Token("filter", inner[2:-1].strip())
        if ":" in inner:
            parts = inner.split(":")
            if len(parts) > 3:
                raise ValueError(f"invalid slice {inner!r}")
            values = [int(part) if part.strip() else None for part in parts]
            while len(values) < 3:
                values.append(None)
            return _Token("slice", slice(values[0], values[1], values[2]))
        if (inner.startswith("'") and inner.endswith("'")) or (inner.startswith('"') and inner.endswith('"')):
            return _Token("child", inner[1:-1])
        return _Token("index", int(inner))

    @staticmethod
    def _child(nodes: list[Any], name: str) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            if isinstance(node, dict) and name in node:
                out.append(node[name])
        return out

    @staticmethod
    def _wildcard(nodes: list[Any]) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            if isinstance(node, dict):
                out.extend(node.values())
            elif isinstance(node, list):
                out.extend(node)
        return out

    @staticmethod
    def _index(nodes: list[Any], index: int) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            if isinstance(node, list):
                try:
                    out.append(node[index])
                except IndexError:
                    pass
        return out

    @staticmethod
    def _slice(nodes: list[Any], value: slice) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            if isinstance(node, list):
                out.extend(node[value])
        return out

    def _recursive(self, nodes: list[Any], name: str) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            for descendant in self._walk(node):
                if name == "*":
                    out.append(descendant)
                elif isinstance(descendant, dict) and name in descendant:
                    out.append(descendant[name])
        return out

    def _filter(self, nodes: list[Any], expression: str) -> list[Any]:
        out: list[Any] = []
        candidates = self._wildcard(nodes)
        for item in candidates:
            if self._eval_filter(item, expression):
                out.append(item)
        return out

    @classmethod
    def _eval_filter(cls, item: Any, expression: str) -> bool:
        match = re.match(r"^@\.(?P<field>[\w.-]+)\s*(?P<op>==|!=|<=|>=|<|>)\s*(?P<rhs>.+)$", expression)
        if not match:
            raise ValueError(f"unsupported filter expression {expression!r}")
        left = cls._resolve_field(item, match.group("field"))
        right = cls._literal(match.group("rhs").strip())
        try:
            return bool(cls._OPS[match.group("op")](left, right))
        except TypeError:
            return bool(cls._OPS[match.group("op")](str(left), str(right)))

    @staticmethod
    def _resolve_field(item: Any, field: str) -> Any:
        current = item
        for part in field.split("."):
            if isinstance(current, dict):
                current = current.get(part)
            else:
                return None
        return current

    @staticmethod
    def _literal(text: str) -> Any:
        if (text.startswith("'") and text.endswith("'")) or (text.startswith('"') and text.endswith('"')):
            return text[1:-1]
        if text.lower() == "true":
            return True
        if text.lower() == "false":
            return False
        if text.lower() == "null":
            return None
        try:
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return text

    def _walk(self, value: Any):
        yield value
        if isinstance(value, dict):
            for child in value.values():
                yield from self._walk(child)
        elif isinstance(value, list):
            for child in value:
                yield from self._walk(child)


__all__ = ["JsonPathQuery"]
''',
    "train_162": r'''
import json
import re
from typing import Any


def sanitize_json_for_embedding(
    obj: Any,
    max_depth: int = 5,
    max_string_len: int = 500,
) -> dict[str, Any]:
    """Clean JSON-like data for vector embedding while preserving signal."""

    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    if max_string_len < 1:
        raise ValueError("max_string_len must be positive")

    cleaned = _clean(obj, depth=0, max_depth=max_depth, max_string_len=max_string_len)
    if isinstance(cleaned, dict):
        return cleaned
    return {"value": cleaned}


def _clean(value: Any, depth: int, max_depth: int, max_string_len: int) -> Any:
    if value is None:
        return _DROP

    if depth >= max_depth and isinstance(value, (dict, list)):
        return _compact(value, max_string_len)

    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, child in value.items():
            cleaned = _clean(child, depth + 1, max_depth, max_string_len)
            if cleaned is _DROP:
                continue
            out[_normalize_string(str(key), max_string_len)] = cleaned
        return out

    if isinstance(value, list):
        out = []
        for child in value:
            cleaned = _clean(child, depth + 1, max_depth, max_string_len)
            if cleaned is not _DROP:
                out.append(cleaned)
        return out

    if isinstance(value, str):
        return _normalize_string(value, max_string_len)

    if isinstance(value, (int, float, bool)):
        return str(value)

    return _normalize_string(str(value), max_string_len)


def _normalize_string(value: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", value).strip()
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3].rstrip() + "..."


def _compact(value: Any, limit: int) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except TypeError:
        text = str(value)
    return _normalize_string(text, limit)


class _Drop:
    pass


_DROP = _Drop()


__all__ = ["sanitize_json_for_embedding"]
''',
    "train_163": r'''
import ast
import json
import re
from typing import Any


def parse_json_with_comments(text: str) -> dict[str, Any]:
    """Parse a JSON5-like object with comments and common relaxed syntax."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("input must be a non-empty string")

    candidate = _strip_comments(text)
    candidate = _replace_hex_numbers(candidate)
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    candidate = re.sub(r"([,{]\s*)([A-Za-z_$][\w$]*)(\s*:)", r'\1"\2"\3', candidate)

    try:
        value = json.loads(_single_quotes_to_double(candidate))
    except Exception:
        py_candidate = candidate
        py_candidate = re.sub(r"\btrue\b", "True", py_candidate, flags=re.I)
        py_candidate = re.sub(r"\bfalse\b", "False", py_candidate, flags=re.I)
        py_candidate = re.sub(r"\bnull\b", "None", py_candidate, flags=re.I)
        value = ast.literal_eval(py_candidate)

    if not isinstance(value, dict):
        raise ValueError(f"expected top-level object, got {type(value).__name__}")
    return value


def _strip_comments(text: str) -> str:
    out: list[str] = []
    i = 0
    quote = ""
    escape = False
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if quote:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = ""
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            end = text.find("\n", i + 2)
            if end < 0:
                break
            out.append("\n")
            i = end + 1
            continue
        if ch == "/" and nxt == "*":
            end = text.find("*/", i + 2)
            if end < 0:
                break
            i = end + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _replace_hex_numbers(text: str) -> str:
    out: list[str] = []
    i = 0
    quote = ""
    escape = False
    while i < len(text):
        ch = text[i]
        if quote:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = ""
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            out.append(ch)
            i += 1
            continue
        match = re.match(r"0x[0-9A-Fa-f]+", text[i:])
        if match:
            out.append(str(int(match.group(0), 16)))
            i += len(match.group(0))
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _single_quotes_to_double(text: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] != "'":
            out.append(text[i])
            i += 1
            continue
        i += 1
        value: list[str] = []
        escape = False
        while i < len(text):
            ch = text[i]
            if escape:
                value.append(ch)
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == "'":
                break
            else:
                value.append(ch)
            i += 1
        if i >= len(text):
            raise ValueError("unterminated single-quoted string")
        out.append(json.dumps("".join(value)))
        i += 1
    return "".join(out)


__all__ = ["parse_json_with_comments"]
''',
    "train_164": r'''
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


class SchemaInferrer:
    """Infer a practical JSON Schema from example JSON objects."""

    def __init__(self, enum_threshold: int = 10) -> None:
        if enum_threshold < 2:
            raise ValueError("enum_threshold must be at least 2")
        self.enum_threshold = enum_threshold
        self.examples: list[dict[str, Any]] = []

    def add(self, obj: dict[str, Any]) -> None:
        if not isinstance(obj, dict):
            raise TypeError("SchemaInferrer.add expects a dict")
        self.examples.append(obj)

    def infer(self, objects: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        samples = objects if objects is not None else self.examples
        if not samples:
            return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object"}
        for obj in samples:
            if not isinstance(obj, dict):
                raise TypeError("all samples must be dicts")
        schema = self._infer_object(samples)
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        return schema

    def _infer_value(self, values: list[Any]) -> dict[str, Any]:
        non_missing = [value for value in values if value is not _MISSING]
        if not non_missing:
            return {}

        type_groups: dict[str, list[Any]] = defaultdict(list)
        for value in non_missing:
            type_groups[_json_type(value)].append(value)

        schemas = [self._schema_for_type(type_name, grouped) for type_name, grouped in type_groups.items()]
        if len(schemas) == 1:
            schema = schemas[0]
        else:
            schema = {"anyOf": schemas}

        enum = self._enum_values(non_missing)
        if enum is not None and "anyOf" not in schema and schema.get("type") not in {"object", "array"}:
            schema["enum"] = enum
        return schema

    def _schema_for_type(self, type_name: str, values: list[Any]) -> dict[str, Any]:
        if type_name == "object":
            return self._infer_object(values)
        if type_name == "array":
            return self._infer_array(values)
        return {"type": type_name}

    def _infer_object(self, objects: list[dict[str, Any]]) -> dict[str, Any]:
        keys = sorted({key for obj in objects for key in obj})
        properties: dict[str, Any] = {}
        required: list[str] = []

        for key in keys:
            values = [obj.get(key, _MISSING) for obj in objects]
            present_count = sum(value is not _MISSING for value in values)
            if present_count == len(objects):
                required.append(key)
            properties[str(key)] = self._infer_value(values)

        schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        return schema

    def _infer_array(self, arrays: list[list[Any]]) -> dict[str, Any]:
        items = [item for array in arrays for item in array]
        schema: dict[str, Any] = {"type": "array"}
        if items:
            schema["items"] = self._infer_value(items)
        else:
            schema["items"] = {}
        return schema

    def _enum_values(self, values: list[Any]) -> list[Any] | None:
        scalar = [value for value in values if _json_type(value) in {"string", "number", "integer", "boolean", "null"}]
        if not scalar or len(scalar) != len(values):
            return None
        counts = Counter(_hashable(value) for value in scalar)
        if 1 < len(counts) < self.enum_threshold:
            return [value for value, _count in counts.keys()]
        return None


class _Missing:
    pass


_MISSING = _Missing()


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int) and not isinstance(value, bool):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def _hashable(value: Any) -> tuple[Any, str]:
    return value, type(value).__name__


__all__ = ["SchemaInferrer"]
''',
    "train_165": r'''
import json
from typing import Any


def json_to_markdown_table(
    data: list[dict[str, Any]],
    sort_by: str | None = None,
    max_value_len: int = 80,
) -> str:
    """Convert a list of flat dictionaries to a markdown table."""

    if not isinstance(data, list):
        raise TypeError("data must be a list of dictionaries")
    if not data:
        return ""
    if any(not isinstance(row, dict) for row in data):
        raise TypeError("every row must be a dictionary")
    if max_value_len < 4:
        raise ValueError("max_value_len must be at least 4")

    columns = _ordered_columns(data)
    rows = list(data)
    if sort_by is not None:
        if sort_by not in columns:
            raise KeyError(f"sort column {sort_by!r} not present")
        rows.sort(key=lambda row: _sort_key(row.get(sort_by)))

    rendered_rows = [[_format_cell(row.get(column, ""), max_value_len) for column in columns] for row in rows]
    rendered_header = [_escape_cell(column) for column in columns]
    widths = [
        max(len(rendered_header[i]), *(len(row[i]) for row in rendered_rows))
        for i in range(len(columns))
    ]

    header_line = "| " + " | ".join(rendered_header[i].ljust(widths[i]) for i in range(len(columns))) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(columns))) + " |"
    body = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(columns))) + " |"
        for row in rendered_rows
    ]
    return "\n".join([header_line, sep_line, *body])


def _ordered_columns(data: list[dict[str, Any]]) -> list[str]:
    columns: list[str] = []
    seen: set[str] = set()
    for row in data:
        for key in row:
            name = str(key)
            if name not in seen:
                seen.add(name)
                columns.append(name)
    return columns


def _format_cell(value: Any, max_len: int) -> str:
    if value is None:
        text = ""
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    else:
        text = str(value)
    text = " ".join(text.split())
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return _escape_cell(text)


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def _sort_key(value: Any) -> tuple[int, Any]:
    if value is None:
        return (1, "")
    if isinstance(value, (int, float, str)):
        return (0, value)
    return (0, str(value))


__all__ = ["json_to_markdown_table"]
''',
    "train_166": r'''
import json
from typing import Any, Callable, IO, Iterator


def parse_ndjson_stream(
    stream: IO[str] | IO[bytes],
    on_object: Callable[[Any], None] | None,
    on_error: Callable[[dict[str, Any]], None] | None = None,
    *,
    chunk_size: int = 65536,
    batch_size: int | None = None,
) -> dict[str, int] | Iterator[list[Any]]:
    """Process a newline-delimited JSON stream.

    In callback mode (``batch_size is None``), the stream is consumed eagerly and
    a stats dict is returned. In batch mode, an iterator of batches is returned;
    callbacks are still invoked as each object/error is encountered.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be positive when provided")

    stats = {"objects": 0, "errors": 0}

    def emit_error(line_number: int, raw: str, exc: Exception) -> None:
        stats["errors"] += 1
        payload = {"line": line_number, "text": raw, "error": str(exc)}
        if on_error is not None:
            on_error(payload)

    def parse_line(raw: str, line_number: int) -> Any:
        line = raw.strip()
        if not line:
            return _SKIP
        try:
            return json.loads(line)
        except Exception as exc:
            emit_error(line_number, raw.rstrip("\r\n"), exc)
            return _SKIP

    def objects() -> Iterator[Any]:
        buffer = ""
        line_number = 0
        while True:
            chunk = stream.read(chunk_size)
            if chunk in ("", b""):
                break
            if isinstance(chunk, bytes):
                chunk = chunk.decode("utf-8", errors="replace")
            buffer += chunk
            lines = buffer.splitlines(keepends=True)
            if lines and not lines[-1].endswith(("\n", "\r")):
                buffer = lines.pop()
            else:
                buffer = ""
            for raw_line in lines:
                line_number += 1
                parsed = parse_line(raw_line, line_number)
                if parsed is _SKIP:
                    continue
                stats["objects"] += 1
                if on_object is not None:
                    on_object(parsed)
                yield parsed
        if buffer:
            line_number += 1
            parsed = parse_line(buffer, line_number)
            if parsed is not _SKIP:
                stats["objects"] += 1
                if on_object is not None:
                    on_object(parsed)
                yield parsed

    if batch_size is not None:
        return _batched(objects(), batch_size)

    for _ in objects():
        pass
    return stats


def _batched(items: Iterator[Any], size: int) -> Iterator[list[Any]]:
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


class _Skip:
    pass


_SKIP = _Skip()


__all__ = ["parse_ndjson_stream"]
''',
    "train_167": r'''
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Table:
    headers: list[str]
    rows: list[list[str]]
    raw_text: str


def extract_tables_from_text(text: str) -> list[Table]:
    """Detect and parse markdown, ASCII bordered, and whitespace tables."""

    if not isinstance(text, str) or not text:
        return []

    lines = text.splitlines()
    tables: list[Table] = []
    occupied: set[int] = set()

    for table, indexes in _parse_pipe_tables(lines):
        tables.append(table)
        occupied.update(indexes)

    for table, indexes in _parse_plus_tables(lines, occupied):
        tables.append(table)
        occupied.update(indexes)

    for table, indexes in _parse_whitespace_tables(lines, occupied):
        tables.append(table)
        occupied.update(indexes)

    return tables


def _parse_pipe_tables(lines: list[str]) -> list[tuple[Table, list[int]]]:
    found: list[tuple[Table, list[int]]] = []
    i = 0
    while i < len(lines) - 1:
        if "|" not in lines[i] or not _is_markdown_separator(lines[i + 1]):
            i += 1
            continue
        start = i
        headers = _split_pipe(lines[i])
        i += 2
        rows: list[list[str]] = []
        while i < len(lines) and "|" in lines[i] and lines[i].strip():
            if not _is_markdown_separator(lines[i]):
                rows.append(_pad(_split_pipe(lines[i]), len(headers)))
            i += 1
        raw = "\n".join(lines[start:i])
        if headers and rows:
            found.append((Table(headers, rows, raw), list(range(start, i))))
    return found


def _parse_plus_tables(lines: list[str], occupied: set[int]) -> list[tuple[Table, list[int]]]:
    found: list[tuple[Table, list[int]]] = []
    i = 0
    while i < len(lines):
        if i in occupied or not re.match(r"^\s*\+[-+=+]+\+\s*$", lines[i]):
            i += 1
            continue
        start = i
        rows: list[list[str]] = []
        i += 1
        while i < len(lines):
            line = lines[i]
            if re.match(r"^\s*\+[-+=+]+\+\s*$", line):
                i += 1
                if rows and (i >= len(lines) or not lines[i].lstrip().startswith("|")):
                    break
                continue
            if line.lstrip().startswith("|"):
                rows.append(_split_pipe(line))
                i += 1
                continue
            break
        if len(rows) >= 2:
            headers = rows[0]
            body = [_pad(row, len(headers)) for row in rows[1:]]
            found.append((Table(headers, body, "\n".join(lines[start:i])), list(range(start, i))))
    return found


def _parse_whitespace_tables(lines: list[str], occupied: set[int]) -> list[tuple[Table, list[int]]]:
    found: list[tuple[Table, list[int]]] = []
    i = 0
    while i < len(lines) - 1:
        if i in occupied or not lines[i].strip():
            i += 1
            continue
        header = _split_columns(lines[i])
        next_row = _split_columns(lines[i + 1])
        if len(header) < 2 or len(next_row) != len(header):
            i += 1
            continue
        start = i
        rows: list[list[str]] = []
        i += 1
        while i < len(lines):
            if i in occupied or not lines[i].strip():
                break
            columns = _split_columns(lines[i])
            if len(columns) != len(header):
                break
            rows.append(columns)
            i += 1
        if rows:
            found.append((Table(header, rows, "\n".join(lines[start:i])), list(range(start, i))))
        else:
            i = start + 1
    return found


def _split_pipe(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_markdown_separator(line: str) -> bool:
    return bool(re.match(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$", line))


def _split_columns(line: str) -> list[str]:
    return [part.strip() for part in re.split(r"\s{2,}|\t+", line.strip()) if part.strip()]


def _pad(row: list[str], width: int) -> list[str]:
    return row[:width] + [""] * max(0, width - len(row))


__all__ = ["Table", "extract_tables_from_text"]
''',
    "train_168": r'''
import copy
import re
from typing import Any


class ConfigValidator:
    """Validate config dictionaries against a compact declarative schema."""

    TYPE_MAP = {
        "str": str,
        "string": str,
        "int": int,
        "integer": int,
        "float": (int, float),
        "number": (int, float),
        "bool": bool,
        "boolean": bool,
        "dict": dict,
        "object": dict,
        "list": list,
        "array": list,
    }

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema.get("fields", schema)
        if not isinstance(self.schema, dict):
            raise TypeError("schema must be a dictionary")

    def validate(self, config: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary")

        valid_config = copy.deepcopy(config)
        errors: list[str] = []

        for field, rules in self.schema.items():
            spec = self._normalize_rules(rules)
            exists, value = self._get(valid_config, field)

            if not exists and "default" in spec:
                self._set(valid_config, field, copy.deepcopy(spec["default"]))
                exists, value = True, spec["default"]

            if spec.get("required") and not exists:
                errors.append(f"{field}: required field missing")
                continue
            if not exists:
                continue

            self._validate_type(field, value, spec, errors)
            self._validate_range(field, value, spec, errors)
            self._validate_pattern(field, value, spec, errors)
            self._validate_enum(field, value, spec, errors)

        for field, rules in self.schema.items():
            spec = self._normalize_rules(rules)
            exists, value = self._get(valid_config, field)
            if not exists or not value:
                continue
            dependencies = spec.get("requires") or spec.get("dependencies") or []
            if isinstance(dependencies, str):
                dependencies = [dependencies]
            for dependency in dependencies:
                dep_exists, _ = self._get(valid_config, dependency)
                if not dep_exists:
                    errors.append(f"{field}: requires {dependency}")

        return valid_config, errors

    def _normalize_rules(self, rules: Any) -> dict[str, Any]:
        if isinstance(rules, dict):
            return rules
        return {"type": rules}

    def _validate_type(self, field: str, value: Any, spec: dict[str, Any], errors: list[str]) -> None:
        expected = spec.get("type")
        if expected is None:
            return
        allowed = expected if isinstance(expected, (list, tuple, set)) else [expected]
        if not any(self._matches_type(value, item) for item in allowed):
            errors.append(f"{field}: expected {expected}, got {type(value).__name__}")

    def _matches_type(self, value: Any, expected: Any) -> bool:
        if isinstance(expected, str):
            py_type = self.TYPE_MAP.get(expected.lower())
            if py_type is None:
                raise ValueError(f"unknown schema type {expected!r}")
            if py_type is int:
                return isinstance(value, int) and not isinstance(value, bool)
            return isinstance(value, py_type)
        if expected is int:
            return isinstance(value, int) and not isinstance(value, bool)
        if isinstance(expected, type):
            return isinstance(value, expected)
        return False

    @staticmethod
    def _validate_range(field: str, value: Any, spec: dict[str, Any], errors: list[str]) -> None:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return
        if "min" in spec and value < spec["min"]:
            errors.append(f"{field}: {value} is below minimum {spec['min']}")
        if "max" in spec and value > spec["max"]:
            errors.append(f"{field}: {value} is above maximum {spec['max']}")

    @staticmethod
    def _validate_pattern(field: str, value: Any, spec: dict[str, Any], errors: list[str]) -> None:
        if "pattern" in spec and isinstance(value, str):
            if not re.search(str(spec["pattern"]), value):
                errors.append(f"{field}: value does not match pattern {spec['pattern']!r}")

    @staticmethod
    def _validate_enum(field: str, value: Any, spec: dict[str, Any], errors: list[str]) -> None:
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"{field}: {value!r} not in enum {spec['enum']!r}")

    @staticmethod
    def _get(config: dict[str, Any], path: str) -> tuple[bool, Any]:
        current: Any = config
        for part in path.split("."):
            if not isinstance(current, dict) or part not in current:
                return False, None
            current = current[part]
        return True, current

    @staticmethod
    def _set(config: dict[str, Any], path: str, value: Any) -> None:
        current = config
        parts = path.split(".")
        for part in parts[:-1]:
            current = current.setdefault(part, {})
            if not isinstance(current, dict):
                raise ValueError(f"cannot set default through non-object at {part}")
        current[parts[-1]] = value


__all__ = ["ConfigValidator"]
''',
    "train_169": r'''
import copy
from typing import Any


def json_patch_apply(
    document: Any,
    patch: list[dict[str, Any]],
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply RFC 6902 JSON Patch operations without mutating the input."""

    if not isinstance(patch, list):
        raise TypeError("patch must be a list of operations")

    current = copy.deepcopy(document)
    applied: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for index, operation in enumerate(patch):
        op_copy = copy.deepcopy(operation)
        try:
            if not isinstance(operation, dict):
                raise TypeError("operation must be an object")
            op_name = operation.get("op")
            path = operation.get("path")
            if op_name not in {"add", "remove", "replace", "move", "copy", "test"}:
                raise ValueError(f"unsupported op {op_name!r}")
            if not isinstance(path, str):
                raise ValueError("path must be a string")
            current = _apply_one(current, operation)
            applied.append(op_copy)
        except Exception as exc:
            failed.append({"index": index, "operation": op_copy, "error": str(exc)})

    return current, applied, failed


def _apply_one(document: Any, operation: dict[str, Any]) -> Any:
    op = operation["op"]
    path = operation["path"]

    if op == "add":
        if "value" not in operation:
            raise ValueError("add requires value")
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _get(document, path)
        return _remove(document, path)
    if op == "replace":
        if "value" not in operation:
            raise ValueError("replace requires value")
        _get(document, path)
        doc = _remove(document, path)
        return _add(doc, path, copy.deepcopy(operation["value"]))
    if op == "move":
        source = operation.get("from")
        if not isinstance(source, str):
            raise ValueError("move requires from")
        value = _get(document, source)
        doc = _remove(document, source)
        return _add(doc, path, value)
    if op == "copy":
        source = operation.get("from")
        if not isinstance(source, str):
            raise ValueError("copy requires from")
        return _add(document, path, copy.deepcopy(_get(document, source)))
    if op == "test":
        if "value" not in operation:
            raise ValueError("test requires value")
        actual = _get(document, path)
        if actual != operation["value"]:
            raise ValueError(f"test failed at {path}: {actual!r} != {operation['value']!r}")
        return document
    raise ValueError(f"unsupported op {op}")


def _tokens(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError("JSON pointer must start with '/'")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer.split("/")[1:]]


def _get(document: Any, pointer: str) -> Any:
    current = document
    for token in _tokens(pointer):
        if isinstance(current, list):
            if token == "-":
                raise ValueError("'-' is not valid for lookup")
            current = current[int(token)]
        elif isinstance(current, dict):
            if token not in current:
                raise KeyError(token)
            current = current[token]
        else:
            raise TypeError("cannot traverse scalar")
    return copy.deepcopy(current)


def _parent(document: Any, pointer: str) -> tuple[Any, str]:
    tokens = _tokens(pointer)
    if not tokens:
        return None, ""
    current = document
    for token in tokens[:-1]:
        if isinstance(current, list):
            current = current[int(token)]
        elif isinstance(current, dict):
            current = current[token]
        else:
            raise TypeError("cannot traverse scalar")
    return current, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    doc = copy.deepcopy(document)
    if pointer == "":
        return value
    parent, token = _parent(doc, pointer)
    if isinstance(parent, list):
        if token == "-":
            parent.append(value)
        else:
            index = int(token)
            if index < 0 or index > len(parent):
                raise IndexError(index)
            parent.insert(index, value)
    elif isinstance(parent, dict):
        parent[token] = value
    else:
        raise TypeError("cannot add into scalar")
    return doc


def _remove(document: Any, pointer: str) -> Any:
    doc = copy.deepcopy(document)
    if pointer == "":
        return None
    parent, token = _parent(doc, pointer)
    if isinstance(parent, list):
        if token == "-":
            raise ValueError("'-' is not valid for remove")
        del parent[int(token)]
    elif isinstance(parent, dict):
        if token not in parent:
            raise KeyError(token)
        del parent[token]
    else:
        raise TypeError("cannot remove from scalar")
    return doc


__all__ = ["json_patch_apply"]
''',
    "train_170": r'''
import datetime as _dt
import json
import re
from typing import Any


def parse_log_to_json(log_text: str, format: str = "auto") -> list[dict[str, Any]]:
    """Convert common log formats to structured dictionaries."""

    if not isinstance(log_text, str) or not log_text:
        return []
    parsers = {
        "jsonl": _parse_json_line,
        "python": _parse_python,
        "syslog": _parse_syslog,
        "nginx": _parse_nginx,
        "apache": _parse_apache,
    }
    if format != "auto" and format not in parsers:
        raise ValueError(f"unknown log format {format!r}")

    objects: list[dict[str, Any]] = []
    for raw in log_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parsed = None
        if format == "auto":
            for parser in parsers.values():
                parsed = parser(line)
                if parsed is not None:
                    break
        else:
            parsed = parsers[format](line)
        if parsed is None:
            parsed = {"timestamp": None, "level": None, "message": line, "extras": {"raw": raw}}
        objects.append(parsed)
    return objects


def _base(timestamp: str | None, level: str | None, message: str, **extras: Any) -> dict[str, Any]:
    return {
        "timestamp": _normalize_timestamp(timestamp) if timestamp else None,
        "level": level.upper() if level else None,
        "message": message,
        "extras": {key: value for key, value in extras.items() if value is not None},
    }


def _parse_json_line(line: str) -> dict[str, Any] | None:
    if not line.startswith("{"):
        return None
    try:
        value = json.loads(line)
    except Exception:
        return None
    if not isinstance(value, dict):
        return None
    timestamp = value.get("timestamp") or value.get("time") or value.get("@timestamp")
    level = value.get("level") or value.get("severity")
    message = value.get("message") or value.get("msg") or ""
    extras = {k: v for k, v in value.items() if k not in {"timestamp", "time", "@timestamp", "level", "severity", "message", "msg"}}
    return _base(str(timestamp) if timestamp else None, str(level) if level else None, str(message), **extras)


def _parse_python(line: str) -> dict[str, Any] | None:
    patterns = [
        r"^(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:,\d{3})?)\s+(?P<level>[A-Z]+)\s+(?P<logger>[\w.-]+)\s*[:-]\s*(?P<msg>.*)$",
        r"^(?P<level>DEBUG|INFO|WARNING|ERROR|CRITICAL)\s*:\s*(?P<logger>[\w.-]+)\s*:\s*(?P<msg>.*)$",
    ]
    for pattern in patterns:
        match = re.match(pattern, line)
        if match:
            return _base(match.groupdict().get("ts"), match.group("level"), match.group("msg"), logger=match.groupdict().get("logger"))
    return None


def _parse_syslog(line: str) -> dict[str, Any] | None:
    pattern = r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+(?P<host>\S+)\s+(?P<proc>[\w./-]+)(?:\[(?P<pid>\d+)\])?:\s*(?P<msg>.*)$"
    match = re.match(pattern, line)
    if not match:
        return None
    msg = match.group("msg")
    level_match = re.search(r"\b(DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|NOTICE)\b", msg, flags=re.I)
    return _base(match.group("ts"), level_match.group(1) if level_match else None, msg, host=match.group("host"), process=match.group("proc"), pid=match.group("pid"))


def _parse_nginx(line: str) -> dict[str, Any] | None:
    pattern = (
        r'^(?P<ip>\S+) \S+ \S+ \[(?P<ts>[^\]]+)\] '
        r'"(?P<method>\S+) (?P<path>[^"]*?) (?P<protocol>HTTP/[^"]+)" '
        r"(?P<status>\d{3}) (?P<size>\S+)(?: \"(?P<referer>[^\"]*)\" \"(?P<agent>[^\"]*)\")?"
    )
    match = re.match(pattern, line)
    if not match:
        return None
    status = int(match.group("status"))
    level = "ERROR" if status >= 500 else "WARNING" if status >= 400 else "INFO"
    message = f"{match.group('method')} {match.group('path')} -> {status}"
    return _base(match.group("ts"), level, message, ip=match.group("ip"), method=match.group("method"), path=match.group("path"), status=status, bytes=match.group("size"), referer=match.groupdict().get("referer"), user_agent=match.groupdict().get("agent"))


def _parse_apache(line: str) -> dict[str, Any] | None:
    common = r'^(?P<ip>\S+) \S+ \S+ \[(?P<ts>[^\]]+)\] "(?P<request>[^"]*)" (?P<status>\d{3}) (?P<size>\S+)'
    match = re.match(common, line)
    if not match:
        return None
    status = int(match.group("status"))
    request = match.group("request")
    level = "ERROR" if status >= 500 else "WARNING" if status >= 400 else "INFO"
    return _base(match.group("ts"), level, f"{request} -> {status}", ip=match.group("ip"), request=request, status=status, bytes=match.group("size"))


def _normalize_timestamp(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S,%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d/%b/%Y:%H:%M:%S %z", "%b %d %H:%M:%S"):
        try:
            parsed = _dt.datetime.strptime(value, fmt)
            if fmt == "%b %d %H:%M:%S":
                parsed = parsed.replace(year=_dt.datetime.now().year)
            return parsed.isoformat()
        except ValueError:
            pass
    return value


__all__ = ["parse_log_to_json"]
''',
    "train_171": r'''
import math
import re
from collections import Counter
from typing import Any, Callable


class HybridRetriever:
    """Combine dense cosine search and BM25 with reciprocal rank fusion."""

    def __init__(
        self,
        embeddings: list[list[float]],
        documents: list[Any],
        embed_fn: Callable[[str], list[float]],
    ) -> None:
        if len(embeddings) != len(documents):
            raise ValueError("embeddings and documents must have the same length")
        self.embeddings = [list(map(float, emb)) for emb in embeddings]
        self.documents = list(documents)
        self.embed_fn = embed_fn
        self.doc_tokens = [self._tokenize(self._text(doc)) for doc in self.documents]
        self.doc_freq = self._document_frequency(self.doc_tokens)
        self.avg_doc_len = sum(len(tokens) for tokens in self.doc_tokens) / max(1, len(self.doc_tokens))

    def search(self, query: str, k: int = 10, alpha: float = 0.5) -> list[tuple[Any, float]]:
        if k <= 0:
            return []
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")

        query_embedding = list(map(float, self.embed_fn(query)))
        dense_scores = [self._cosine(query_embedding, embedding) for embedding in self.embeddings]
        sparse_scores = [self._bm25(query, index) for index in range(len(self.documents))]

        dense_rank = self._rank(dense_scores)
        sparse_rank = self._rank(sparse_scores)
        fused: dict[int, float] = {}
        rrf_k = 60.0
        for rank, index in enumerate(dense_rank, start=1):
            fused[index] = fused.get(index, 0.0) + alpha / (rrf_k + rank)
        for rank, index in enumerate(sparse_rank, start=1):
            fused[index] = fused.get(index, 0.0) + (1.0 - alpha) / (rrf_k + rank)

        ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [(self.documents[index], score) for index, score in ordered]

    def _bm25(self, query: str, doc_index: int, k1: float = 1.5, b: float = 0.75) -> float:
        tokens = self._tokenize(query)
        doc_tokens = self.doc_tokens[doc_index]
        if not tokens or not doc_tokens:
            return 0.0
        counts = Counter(doc_tokens)
        score = 0.0
        total_docs = max(1, len(self.documents))
        doc_len = len(doc_tokens)
        for token in tokens:
            df = self.doc_freq.get(token, 0)
            if not df:
                continue
            idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            tf = counts[token]
            denom = tf + k1 * (1 - b + b * doc_len / max(self.avg_doc_len, 1e-9))
            score += idf * (tf * (k1 + 1)) / denom
        return score

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    @staticmethod
    def _rank(scores: list[float]) -> list[int]:
        return sorted(range(len(scores)), key=lambda index: (-scores[index], index))

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[A-Za-z0-9_]+", text.lower())

    @classmethod
    def _document_frequency(cls, tokenized_docs: list[list[str]]) -> dict[str, int]:
        df: dict[str, int] = {}
        for tokens in tokenized_docs:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        return df

    @staticmethod
    def _text(document: Any) -> str:
        if isinstance(document, str):
            return document
        if isinstance(document, dict):
            for key in ("text", "content", "body", "title"):
                if key in document:
                    return str(document[key])
        return str(document)


__all__ = ["HybridRetriever"]
''',
    "train_172": r'''
import difflib
import math
import re
from collections import Counter
from typing import Any, Callable


class RetrievalFallbackChain:
    """Try vector, hybrid, keyword, then fuzzy retrieval until confidence is high."""

    def __init__(
        self,
        documents: list[Any],
        embeddings: list[list[float]] | None = None,
        embed_fn: Callable[[str], list[float]] | None = None,
        threshold: float = 0.2,
    ) -> None:
        self.documents = list(documents)
        self.embeddings = [list(map(float, emb)) for emb in embeddings] if embeddings is not None else None
        self.embed_fn = embed_fn
        self.threshold = threshold
        if self.embeddings is not None and len(self.embeddings) != len(self.documents):
            raise ValueError("embeddings and documents must have the same length")
        self.tokens = [self._tokenize(self._text(doc)) for doc in self.documents]
        self.df = self._df(self.tokens)
        self.avg_len = sum(len(tokens) for tokens in self.tokens) / max(1, len(self.tokens))

    def search(self, query: str, k: int = 10) -> tuple[list[Any], str, list[float]]:
        strategies = [
            ("vector", self._vector_search),
            ("hybrid", self._hybrid_search),
            ("keyword", self._keyword_search),
            ("fuzzy", self._fuzzy_search),
        ]
        last_results: list[tuple[int, float]] = []
        last_name = "none"
        for name, strategy in strategies:
            if name in {"vector", "hybrid"} and (self.embeddings is None or self.embed_fn is None):
                continue
            results = strategy(query, k)
            last_results = results
            last_name = name
            top_score = results[0][1] if results else 0.0
            if top_score >= self.threshold:
                break
        return [self.documents[index] for index, _ in last_results], last_name, [score for _, score in last_results]

    def _vector_search(self, query: str, k: int) -> list[tuple[int, float]]:
        query_emb = list(map(float, self.embed_fn(query)))  # type: ignore[misc]
        scores = [self._cosine(query_emb, emb) for emb in self.embeddings or []]
        return self._top(scores, k)

    def _hybrid_search(self, query: str, k: int) -> list[tuple[int, float]]:
        vector = dict(self._vector_search(query, len(self.documents)))
        keyword = dict(self._keyword_search(query, len(self.documents)))
        fused = {idx: 0.5 * vector.get(idx, 0.0) + 0.5 * keyword.get(idx, 0.0) for idx in range(len(self.documents))}
        return sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]

    def _keyword_search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = [self._bm25(query, index) for index in range(len(self.documents))]
        max_score = max(scores, default=0.0)
        if max_score > 0:
            scores = [score / max_score for score in scores]
        return self._top(scores, k)

    def _fuzzy_search(self, query: str, k: int) -> list[tuple[int, float]]:
        query_norm = " ".join(self._tokenize(query))
        scores = [difflib.SequenceMatcher(None, query_norm, " ".join(tokens)).ratio() for tokens in self.tokens]
        return self._top(scores, k)

    def _bm25(self, query: str, index: int) -> float:
        query_tokens = self._tokenize(query)
        doc_tokens = self.tokens[index]
        counts = Counter(doc_tokens)
        score = 0.0
        total = max(1, len(self.documents))
        for token in query_tokens:
            if token not in self.df:
                continue
            tf = counts[token]
            idf = math.log(1 + (total - self.df[token] + 0.5) / (self.df[token] + 0.5))
            denom = tf + 1.5 * (1 - 0.75 + 0.75 * len(doc_tokens) / max(self.avg_len, 1e-9))
            score += idf * (tf * 2.5) / denom if denom else 0.0
        return score

    @staticmethod
    def _top(scores: list[float], k: int) -> list[tuple[int, float]]:
        return sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))[:k]

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[A-Za-z0-9_]+", text.lower())

    @classmethod
    def _df(cls, docs: list[list[str]]) -> dict[str, int]:
        out: dict[str, int] = {}
        for tokens in docs:
            for token in set(tokens):
                out[token] = out.get(token, 0) + 1
        return out

    @staticmethod
    def _text(doc: Any) -> str:
        if isinstance(doc, str):
            return doc
        if isinstance(doc, dict):
            return str(doc.get("text") or doc.get("content") or doc.get("body") or doc)
        return str(doc)


__all__ = ["RetrievalFallbackChain"]
''',
    "train_173": r'''
from __future__ import annotations

from typing import Any, Callable


def rerank_with_cross_encoder(
    query: str,
    candidates: list[Any],
    model_fn: Callable[..., Any],
    batch_size: int = 16,
) -> list[tuple[Any, float]]:
    """Rerank candidates with a cross-encoder scoring function.

    ``model_fn`` may accept ``(query, doc)`` for single scoring or
    ``(query, [docs])`` for batch scoring. Scores are min-max normalized and
    ties are broken by the original retrieval rank.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    normalized_candidates = [_candidate_doc(candidate, rank) for rank, candidate in enumerate(candidates)]
    if not normalized_candidates:
        return []

    raw_scores: list[float] = []
    for start in range(0, len(normalized_candidates), batch_size):
        batch = normalized_candidates[start : start + batch_size]
        docs = [doc for _candidate, doc, _rank in batch]
        try:
            scores = model_fn(query, docs)
            if not isinstance(scores, (list, tuple)) or len(scores) != len(docs):
                raise TypeError("batch scorer returned wrong shape")
            raw_scores.extend(float(score) for score in scores)
        except Exception:
            for doc in docs:
                raw_scores.append(float(model_fn(query, doc)))

    scaled_scores = _minmax(raw_scores)
    ranked = [
        (candidate, score, rank)
        for (candidate, _doc, rank), score in zip(normalized_candidates, scaled_scores)
    ]
    ranked.sort(key=lambda item: (-item[1], item[2]))
    return [(candidate, score) for candidate, score, _rank in ranked]


def _candidate_doc(candidate: Any, rank: int) -> tuple[Any, str, int]:
    if isinstance(candidate, dict):
        for key in ("text", "content", "document", "body"):
            if key in candidate:
                return candidate, str(candidate[key]), rank
    if isinstance(candidate, (tuple, list)) and candidate:
        return candidate, str(candidate[0]), rank
    return candidate, str(candidate), rank


def _minmax(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo = min(scores)
    hi = max(scores)
    if hi == lo:
        return [1.0 for _ in scores]
    return [(score - lo) / (hi - lo) for score in scores]


__all__ = ["rerank_with_cross_encoder"]
''',
    "train_174": r'''
import re
from typing import Any


class QueryExpander:
    """Generate deterministic search variants from configurable dictionaries."""

    def __init__(
        self,
        synonyms: dict[str, list[str]] | None = None,
        acronyms: dict[str, str] | None = None,
        hierarchy: dict[str, dict[str, list[str]]] | None = None,
        max_variants: int = 20,
    ) -> None:
        self.synonyms = {key.lower(): values for key, values in (synonyms or {}).items()}
        self.acronyms = {key.lower(): value for key, value in (acronyms or {}).items()}
        self.hierarchy = {key.lower(): value for key, value in (hierarchy or {}).items()}
        self.max_variants = max_variants

    def expand(self, query: str) -> list[str]:
        if not isinstance(query, str) or not query.strip():
            return []
        base = _normalize_spaces(query)
        variants: list[str] = []
        self._add(variants, base)

        for term, replacements in self.synonyms.items():
            if _contains_term(base, term):
                for replacement in replacements:
                    self._add(variants, _replace_term(base, term, replacement))

        for short, long_form in self.acronyms.items():
            if _contains_term(base, short):
                self._add(variants, _replace_term(base, short, long_form))
                self._add(variants, f"{base} {long_form}")
            if _contains_term(base, long_form):
                self._add(variants, _replace_term(base, long_form, short.upper()))

        for term, relations in self.hierarchy.items():
            if _contains_term(base, term):
                for related in relations.get("hyponyms", []):
                    self._add(variants, _replace_term(base, term, related))
                for related in relations.get("hypernyms", []):
                    self._add(variants, f"{base} {related}")

        for part in self._decompose(base):
            self._add(variants, part)

        return variants[: self.max_variants]

    def _decompose(self, query: str) -> list[str]:
        separators = r"\b(?:and|or|versus|vs\.?|with|without|then)\b|[;?]"
        parts = [_normalize_spaces(part) for part in re.split(separators, query, flags=re.I)]
        return [part for part in parts if len(part.split()) >= 2 and part.lower() != query.lower()]

    def _add(self, variants: list[str], value: str) -> None:
        normalized = _normalize_spaces(value)
        if normalized and normalized.lower() not in {item.lower() for item in variants}:
            variants.append(normalized)


def _normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _contains_term(text: str, term: str) -> bool:
    return re.search(rf"\b{re.escape(term)}\b", text, flags=re.I) is not None


def _replace_term(text: str, term: str, replacement: str) -> str:
    return re.sub(rf"\b{re.escape(term)}\b", replacement, text, flags=re.I)


__all__ = ["QueryExpander"]
''',
    "train_175": r'''
import math
from statistics import mean
from typing import Any


def evaluate_retrieval_quality(
    queries: list[Any],
    retrieved: dict[Any, list[Any]] | list[list[Any]],
    relevant: dict[Any, set[Any] | list[Any]] | list[set[Any] | list[Any]],
    k_values: list[int] | None = None,
) -> dict[str, Any]:
    """Compute standard ranking metrics for retrieval evaluation."""

    if k_values is None:
        k_values = [1, 3, 5, 10]
    k_values = sorted({k for k in k_values if k > 0})
    per_query: dict[str, dict[str, float]] = {}

    for idx, query in enumerate(queries):
        qid = str(query)
        docs = _lookup(retrieved, query, idx)
        rel = set(_lookup(relevant, query, idx))
        scores: dict[str, float] = {}
        for k in k_values:
            scores[f"precision@{k}"] = _precision_at_k(docs, rel, k)
            scores[f"recall@{k}"] = _recall_at_k(docs, rel, k)
            scores[f"ndcg@{k}"] = _ndcg_at_k(docs, rel, k)
        scores["map"] = _average_precision(docs, rel)
        scores["mrr"] = _reciprocal_rank(docs, rel)
        per_query[qid] = scores

    aggregate: dict[str, float] = {}
    metric_names = sorted({metric for scores in per_query.values() for metric in scores})
    for metric in metric_names:
        values = [scores[metric] for scores in per_query.values()]
        aggregate[metric] = mean(values) if values else 0.0

    return {"per_query": per_query, "aggregate": aggregate}


def _lookup(container: Any, query: Any, index: int) -> list[Any]:
    if isinstance(container, dict):
        value = container.get(query, container.get(str(query), []))
    else:
        value = container[index] if index < len(container) else []
    return list(value or [])


def _precision_at_k(docs: list[Any], relevant: set[Any], k: int) -> float:
    if k <= 0:
        return 0.0
    top = docs[:k]
    if not top:
        return 0.0
    return sum(1 for doc in top if doc in relevant) / k


def _recall_at_k(docs: list[Any], relevant: set[Any], k: int) -> float:
    if not relevant:
        return 0.0
    top = docs[:k]
    return sum(1 for doc in top if doc in relevant) / len(relevant)


def _average_precision(docs: list[Any], relevant: set[Any]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc in enumerate(docs, start=1):
        if doc in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def _reciprocal_rank(docs: list[Any], relevant: set[Any]) -> float:
    for rank, doc in enumerate(docs, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(docs: list[Any], relevant: set[Any], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for rank, doc in enumerate(docs[:k], start=1):
        if doc in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal if ideal else 0.0


__all__ = ["evaluate_retrieval_quality"]
''',
    "train_176": r'''
from __future__ import annotations

import re
from typing import Any, Callable


class ContextWindowPacker:
    """Pack ranked retrieval results into a fixed token budget."""

    def __init__(
        self,
        token_budget: int,
        token_counter: Callable[[str], int] | None = None,
        reserve_tokens: int = 0,
    ) -> None:
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        self.token_budget = token_budget
        self.token_counter = token_counter or self._default_token_count
        self.reserve_tokens = max(0, reserve_tokens)

    def pack(
        self,
        ranked_results: list[Any],
        token_budget: int | None = None,
    ) -> tuple[str, list[str], list[str], int]:
        budget = (token_budget or self.token_budget) - self.reserve_tokens
        if budget <= 0:
            return "", [], [], 0

        normalized = [self._normalize(result, index) for index, result in enumerate(ranked_results)]
        normalized.sort(key=lambda item: (-item["score"], item["rank"]))

        chunks: list[str] = []
        included: list[str] = []
        truncated: list[str] = []
        used = 0

        for item in normalized:
            header = self._header(item)
            header_tokens = self.token_counter(header)
            remaining = budget - used - header_tokens
            if remaining <= 0:
                break
            body = item["text"].strip()
            body_tokens = self.token_counter(body)
            if body_tokens > remaining:
                body = self._truncate_to_tokens(body, remaining)
                body_tokens = self.token_counter(body)
                truncated.append(item["id"])
            if body_tokens <= 0:
                continue
            chunk = header + body
            chunks.append(chunk)
            included.append(item["id"])
            used += header_tokens + body_tokens

        return "\n\n".join(chunks), included, truncated, used

    def _normalize(self, result: Any, rank: int) -> dict[str, Any]:
        if isinstance(result, dict):
            text = str(result.get("text") or result.get("content") or result.get("body") or "")
            score = float(result.get("score", result.get("relevance", 0.0)))
            doc_id = str(result.get("id", result.get("doc_id", rank)))
            metadata = dict(result.get("metadata", {}))
        elif isinstance(result, (tuple, list)) and result:
            doc = result[0]
            score = float(result[1]) if len(result) > 1 and isinstance(result[1], (int, float)) else 0.0
            if isinstance(doc, dict):
                text = str(doc.get("text") or doc.get("content") or doc.get("body") or "")
                doc_id = str(doc.get("id", doc.get("doc_id", rank)))
                metadata = dict(doc.get("metadata", {}))
            else:
                text = str(doc)
                doc_id = str(rank)
                metadata = {}
        else:
            text = str(result)
            score = 0.0
            doc_id = str(rank)
            metadata = {}
        return {"id": doc_id, "text": text, "score": score, "metadata": metadata, "rank": rank}

    def _header(self, item: dict[str, Any]) -> str:
        metadata = " ".join(f"{key}={value}" for key, value in sorted(item["metadata"].items()))
        suffix = f" {metadata}" if metadata else ""
        return f"[doc_id={item['id']} score={item['score']:.4f}{suffix}]\n"

    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        tokens = re.findall(r"\S+\s*", text)
        if max_tokens <= 0:
            return ""
        return "".join(tokens[:max_tokens]).rstrip() + "\n[truncated]"

    @staticmethod
    def _default_token_count(text: str) -> int:
        return len(re.findall(r"\S+", text))


__all__ = ["ContextWindowPacker"]
''',
    "train_177": r'''
import hashlib
import json
import pickle
import time
from collections import OrderedDict
from typing import Any


class CachedRetriever:
    """LRU+TTL cache wrapper for retrievers exposing ``search``."""

    def __init__(
        self,
        retriever: Any,
        ttl_seconds: float = 300.0,
        max_entries: int = 1024,
        max_cache_size_bytes: int = 50_000_000,
    ) -> None:
        self.retriever = retriever
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.max_cache_size_bytes = max_cache_size_bytes
        self.cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.current_size = 0
        self.hits = 0
        self.misses = 0

    def search(self, query: str, k: int = 10, filters: dict[str, Any] | None = None) -> Any:
        key = self._key(query, k, filters)
        now = time.time()
        entry = self.cache.get(key)
        if entry and now - entry["created_at"] <= self.ttl_seconds:
            self.hits += 1
            self.cache.move_to_end(key)
            return pickle.loads(entry["payload"])

        if entry:
            self._remove(key)
        self.misses += 1
        result = self._call_retriever(query, k, filters)
        self._store(key, result)
        return result

    def invalidate_doc(self, doc_id: str) -> int:
        removed = 0
        for key in list(self.cache):
            if doc_id in self.cache[key].get("doc_ids", set()):
                self._remove(key)
                removed += 1
        return removed

    def clear(self) -> None:
        self.cache.clear()
        self.current_size = 0

    def stats(self) -> dict[str, float]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / total if total else 0.0,
            "entries": len(self.cache),
            "bytes": self.current_size,
        }

    def _call_retriever(self, query: str, k: int, filters: dict[str, Any] | None) -> Any:
        try:
            return self.retriever.search(query, k=k, filters=filters)
        except TypeError:
            if filters:
                return self.retriever.search(query, k=k)
            return self.retriever.search(query, k)

    def _store(self, key: str, result: Any) -> None:
        payload = pickle.dumps(result)
        size = len(payload)
        doc_ids = self._extract_doc_ids(result)
        self.cache[key] = {"payload": payload, "size": size, "created_at": time.time(), "doc_ids": doc_ids}
        self.current_size += size
        self.cache.move_to_end(key)
        self._evict()

    def _evict(self) -> None:
        while self.cache and (len(self.cache) > self.max_entries or self.current_size > self.max_cache_size_bytes):
            old_key, _ = next(iter(self.cache.items()))
            self._remove(old_key)

    def _remove(self, key: str) -> None:
        entry = self.cache.pop(key, None)
        if entry:
            self.current_size -= entry["size"]

    def _key(self, query: str, k: int, filters: dict[str, Any] | None) -> str:
        payload = {
            "query_hash": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "k": k,
            "filters": filters or {},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def _extract_doc_ids(self, result: Any) -> set[str]:
        ids: set[str] = set()
        items = result if isinstance(result, list) else result[0] if isinstance(result, tuple) and result else []
        for item in items if isinstance(items, list) else []:
            doc = item[0] if isinstance(item, (tuple, list)) and item else item
            if isinstance(doc, dict):
                value = doc.get("id", doc.get("doc_id"))
                if value is not None:
                    ids.add(str(value))
        return ids


__all__ = ["CachedRetriever"]
''',
    "train_178": r'''
import math
from typing import Any


def implement_maximal_marginal_relevance(
    query_embedding: list[float],
    doc_embeddings: list[list[float]],
    doc_ids: list[Any],
    k: int = 10,
    lambda_param: float = 0.5,
) -> list[tuple[Any, float]]:
    """Select relevant and diverse documents using Maximal Marginal Relevance."""

    if len(doc_embeddings) != len(doc_ids):
        raise ValueError("doc_embeddings and doc_ids must have the same length")
    if not 0.0 <= lambda_param <= 1.0:
        raise ValueError("lambda_param must be between 0 and 1")
    if k <= 0 or not doc_embeddings:
        return []

    query = list(map(float, query_embedding))
    docs = [list(map(float, embedding)) for embedding in doc_embeddings]
    relevance = [_cosine(query, embedding) for embedding in docs]
    selected: list[int] = []
    remaining = set(range(len(docs)))
    scores: dict[int, float] = {}

    while remaining and len(selected) < k:
        best_index = None
        best_score = -float("inf")
        for index in remaining:
            diversity_penalty = 0.0
            if selected:
                diversity_penalty = max(_cosine(docs[index], docs[chosen]) for chosen in selected)
            mmr = lambda_param * relevance[index] - (1.0 - lambda_param) * diversity_penalty
            if mmr > best_score or (mmr == best_score and (best_index is None or index < best_index)):
                best_score = mmr
                best_index = index
        if best_index is None:
            break
        selected.append(best_index)
        remaining.remove(best_index)
        scores[best_index] = best_score

    return [(doc_ids[index], scores[index]) for index in selected]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


__all__ = ["implement_maximal_marginal_relevance"]
''',
    "train_179": r'''
import re
from typing import Any


class FilteredRetriever:
    """Apply metadata filters before delegating to an optional retriever."""

    def __init__(self, documents: list[dict[str, Any]], retriever: Any | None = None) -> None:
        self.documents = list(documents)
        self.retriever = retriever

    def search(
        self,
        query: str,
        filters: dict[str, Any] | list[dict[str, Any]] | None = None,
        k: int = 10,
    ) -> list[dict[str, Any]]:
        candidates = [doc for doc in self.documents if self._matches(doc.get("metadata", doc), filters)]
        if self.retriever is not None:
            return self._delegate(query, candidates, filters, k)
        return self._keyword_rank(query, candidates)[:k]

    def _delegate(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        filters: Any,
        k: int,
    ) -> list[dict[str, Any]]:
        if hasattr(self.retriever, "set_documents"):
            self.retriever.set_documents(candidates)
            return self.retriever.search(query, k=k)
        try:
            return self.retriever.search(query, k=k, documents=candidates, filters=filters)
        except TypeError:
            ranked = self.retriever.search(query, k=max(k, len(candidates)))
            allowed = {id(doc): doc for doc in candidates}
            out: list[dict[str, Any]] = []
            for item in ranked:
                doc = item[0] if isinstance(item, (tuple, list)) and item else item
                if isinstance(doc, dict) and id(doc) in allowed:
                    out.append(doc)
                    if len(out) >= k:
                        break
            return out

    def _matches(self, metadata: dict[str, Any], filters: Any) -> bool:
        if not filters:
            return True
        if isinstance(filters, list):
            return all(self._matches(metadata, item) for item in filters)
        if "and" in filters:
            return all(self._matches(metadata, item) for item in filters["and"])
        if "or" in filters:
            return any(self._matches(metadata, item) for item in filters["or"])
        field = filters.get("field")
        op = filters.get("op", "eq")
        expected = filters.get("value")
        actual = self._get(metadata, str(field))
        return self._compare(actual, op, expected)

    @staticmethod
    def _get(metadata: dict[str, Any], path: str) -> Any:
        current: Any = metadata
        for part in path.split("."):
            if not isinstance(current, dict):
                return None
            current = current.get(part)
        return current

    @staticmethod
    def _compare(actual: Any, op: str, expected: Any) -> bool:
        if op in {"eq", "=", "=="}:
            return actual == expected
        if op in {"ne", "!=", "not"}:
            return actual != expected
        if op in {"gt", "lt", "gte", "lte"}:
            try:
                left, right = _coerce_pair(actual, expected)
            except Exception:
                return False
            return {
                "gt": left > right,
                "lt": left < right,
                "gte": left >= right,
                "lte": left <= right,
            }[op]
        if op == "contains":
            if isinstance(actual, (list, tuple, set)):
                return expected in actual
            return str(expected).lower() in str(actual).lower()
        if op == "regex":
            return re.search(str(expected), str(actual)) is not None
        raise ValueError(f"unsupported filter operation {op!r}")

    @staticmethod
    def _keyword_rank(query: str, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        terms = set(re.findall(r"[A-Za-z0-9_]+", query.lower()))
        scored: list[tuple[dict[str, Any], int]] = []
        for doc in docs:
            text = str(doc.get("text") or doc.get("content") or doc.get("body") or doc)
            tokens = set(re.findall(r"[A-Za-z0-9_]+", text.lower()))
            scored.append((doc, len(terms & tokens)))
        scored.sort(key=lambda item: -item[1])
        return [doc for doc, _score in scored]


def _coerce_pair(left: Any, right: Any) -> tuple[Any, Any]:
    for caster in (float, str):
        try:
            return caster(left), caster(right)
        except Exception:
            continue
    return left, right


__all__ = ["FilteredRetriever"]
''',
    "train_180": r'''
import re
from typing import Any, Callable


class SlidingWindowRetriever:
    """Retrieve for query sub-sentences, dedupe, then rescore against full query."""

    def __init__(
        self,
        retriever: Any,
        scorer: Callable[[str, Any], float] | None = None,
        max_subqueries: int = 8,
    ) -> None:
        self.retriever = retriever
        self.scorer = scorer or self._lexical_score
        self.max_subqueries = max_subqueries

    def search(
        self,
        query: str,
        top_k_per_subquery: int = 5,
        final_k: int = 10,
    ) -> tuple[list[tuple[Any, float]], dict[str, list[tuple[Any, float]]]]:
        subqueries = self._split_query(query)[: self.max_subqueries] or [query]
        per_subquery: dict[str, list[tuple[Any, float]]] = {}
        merged: dict[str, dict[str, Any]] = {}

        for subquery in subqueries:
            raw_results = self._search_once(subquery, top_k_per_subquery)
            normalized = [self._normalize(result, rank) for rank, result in enumerate(raw_results)]
            per_subquery[subquery] = [(item["doc"], item["score"]) for item in normalized]
            for item in normalized:
                key = item["id"]
                existing = merged.get(key)
                if existing is None:
                    merged[key] = item
                    merged[key]["subquery_hits"] = 1
                else:
                    existing["score"] = max(existing["score"], item["score"])
                    existing["subquery_hits"] += 1

        rescored: list[tuple[Any, float]] = []
        for item in merged.values():
            full_score = float(self.scorer(query, item["doc"]))
            combined = 0.7 * full_score + 0.2 * item["score"] + 0.1 * item["subquery_hits"]
            rescored.append((item["doc"], combined))
        rescored.sort(key=lambda item: -item[1])
        return rescored[:final_k], per_subquery

    def _search_once(self, query: str, k: int) -> list[Any]:
        try:
            return list(self.retriever.search(query, k=k))
        except TypeError:
            return list(self.retriever.search(query, k))

    def _split_query(self, query: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+|\s+\b(?:and|then|also|while)\b\s+", query)
        clean = [" ".join(part.split()) for part in parts if len(part.split()) >= 2]
        return clean

    def _normalize(self, result: Any, rank: int) -> dict[str, Any]:
        if isinstance(result, (tuple, list)) and result:
            doc = result[0]
            score = float(result[1]) if len(result) > 1 and isinstance(result[1], (int, float)) else 1.0 / (rank + 1)
        else:
            doc = result
            score = 1.0 / (rank + 1)
        return {"id": self._doc_id(doc, rank), "doc": doc, "score": score}

    @staticmethod
    def _doc_id(doc: Any, rank: int) -> str:
        if isinstance(doc, dict):
            value = doc.get("id", doc.get("doc_id"))
            if value is not None:
                return str(value)
        return str(hash(str(doc))) if doc is not None else str(rank)

    @staticmethod
    def _lexical_score(query: str, doc: Any) -> float:
        text = doc.get("text") if isinstance(doc, dict) else str(doc)
        q_terms = set(re.findall(r"[A-Za-z0-9_]+", query.lower()))
        d_terms = set(re.findall(r"[A-Za-z0-9_]+", str(text).lower()))
        if not q_terms:
            return 0.0
        return len(q_terms & d_terms) / len(q_terms)


__all__ = ["SlidingWindowRetriever"]
''',
}


def _load_questions() -> list[dict[str, str]]:
    text = SOURCE.read_text(encoding="utf-8")
    match = re.search(r"```json\s*(\[.*?\])\s*```", text, flags=re.DOTALL)
    if not match:
        raise RuntimeError(f"could not find JSON question block in {SOURCE}")
    questions = json.loads(match.group(1))
    if not isinstance(questions, list):
        raise RuntimeError("question block did not contain a JSON array")
    return questions


def build_records() -> list[dict[str, str]]:
    questions = _load_questions()
    ids = [item["id"] for item in questions]
    missing = sorted(set(ids) - set(ANSWERS))
    extra = sorted(set(ANSWERS) - set(ids))
    if missing or extra:
        raise RuntimeError(f"answer id mismatch: missing={missing}, extra={extra}")

    records: list[dict[str, str]] = []
    for question in questions:
        answer = ANSWERS[question["id"]].strip() + "\n"
        compile(answer, f"<{question['id']}>", "exec")
        records.append(
            {
                "id": question["id"],
                "category": question["category"],
                "question": question["question"],
                "answer": answer,
            }
        )
    return records


def main() -> None:
    records = build_records()
    OUTPUT.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(records)} answers)")


if __name__ == "__main__":
    main()
