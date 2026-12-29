import re
from pathlib import Path

LEARNINGS_PATH = Path(__file__).resolve().parent.parent.parent / "LEARNINGS.md"
RULE_LINE_RE = re.compile(r"^- \*\*Rule:\*\*\s*(.+)$", re.MULTILINE)
SECTION_RE = re.compile(r"^##\s+(L\d+[^\n]*)", re.MULTILINE)


def load_learnings_rules(max_chars: int = 4000, path: Path | None = None) -> str:
    """Load concise prevention rules from LEARNINGS.md for generator prompt injection."""
    target = path or LEARNINGS_PATH
    if not target.is_file():
        return ""
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return ""

    parts = re.split(r"(?=^##\s+L\d+)", text, flags=re.MULTILINE)
    bullets: list[str] = []
    for block in parts:
        head_match = SECTION_RE.search(block)
        rule_match = RULE_LINE_RE.search(block)
        if head_match and rule_match:
            lid = head_match.group(1).split("—", 1)[0].strip()
            bullets.append(f"- [{lid}] {rule_match.group(1).strip()}")

    if not bullets:
        return ""
    joined = "\n".join(bullets)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rsplit("\n", 1)[0]
    return "\n\nLessons from past failures (follow strictly):\n" + joined
