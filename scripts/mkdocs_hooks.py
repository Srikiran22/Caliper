"""MkDocs hooks keeping strict link validation active while rewriting valid repo-root links."""

from __future__ import annotations

import re
from pathlib import Path

_LINK_RE = re.compile(r"(!?\[[^\]]*\]\()([^)]+)(\))")


def on_page_markdown(markdown: str, page, config, files) -> str:
    """Rewrite valid repository-root relative links outside docs/ to GitHub blob URLs during site build."""
    docs_dir = Path(config["docs_dir"]).resolve()
    repo_root = docs_dir.parent
    repo_url = str(config.get("repo_url") or "").rstrip("/")
    if not repo_url:
        return markdown

    page_dir = (docs_dir / page.file.src_path).parent.resolve()

    def _replace(match: re.Match[str]) -> str:
        prefix, raw_target, suffix = match.groups()
        target = raw_target.strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        rel_part, *frag = target.split("#", 1)
        if not rel_part:
            return match.group(0)
        resolved = (page_dir / rel_part).resolve()
        # Leave intra-docs targets and broken paths untouched so strict validation still checks them.
        if docs_dir in resolved.parents or resolved == docs_dir:
            return match.group(0)
        if repo_root in resolved.parents and resolved.exists():
            repo_rel = resolved.relative_to(repo_root).as_posix()
            anchor = f"#{frag[0]}" if frag else ""
            return f"{prefix}{repo_url}/blob/main/{repo_rel}{anchor}{suffix}"
        return match.group(0)

    out_lines: list[str] = []
    in_fence = False
    for line in markdown.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out_lines.append(line)
            continue
        out_lines.append(line if in_fence else _LINK_RE.sub(_replace, line))
    return "".join(out_lines)
