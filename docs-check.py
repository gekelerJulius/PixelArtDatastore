#!/usr/bin/env python3
"""Check every Markdown file against the documentation rules (docs/rules/docs.md).

    ./docs-check.py               # the whole repo, orphans included
    ./docs-check.py FILE...       # these files (the edit hook), no orphan check
    ./docs-check.py --wrap FILE   # rewrap prose lines over the width, then check

Exit 1 and one line per problem when anything fails. Exceptions are EXCEPT below, each approved by the owner.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

MAX_LINES = 300
WIDTH = 120
# path -> the owner's reason. Nothing goes here without the owner's approval.
EXCEPT = {}
FIXED_NAMES = {"README.md", "SKILL.md", "CLAUDE.md", "AGENTS.md", "TODO.md"}
NAME = re.compile(r"[a-z0-9][a-z0-9.-]*\.md$")
LINK = re.compile(r"\]\(([^)\s]+)\)")
# a wrapped line must not start with something that changes its meaning
BLOCK_START = re.compile(r"(\d+[.)]|[-*+>#|]|=+|`{3}|~{3})(\s|$)")
ROOT = os.path.dirname(os.path.abspath(__file__))


def repo_files():
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "*.md"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.split()
    return [f for f in out if not f.startswith("scratchpad/") and os.path.isfile(os.path.join(ROOT, f))]


def prose(lines):
    """Yield (index, line) for lines the width rule applies to: not code, tables, headings or HTML."""
    fence = None
    for i, l in enumerate(lines):
        s = l.lstrip()
        if s.startswith(("```", "~~~")):
            fence = None if fence and s.startswith(fence) else (fence or s[:3])
        elif not fence and not s.startswith(("|", "#", "<")):
            yield i, l


def wrap_line(l):
    """Break one long line at spaces; continuation lines keep its quote and list indent."""
    head = re.match(r"\s*(?:>\s*)*(?:(?:[-*+]|\d+[.)])\s+)?", l).group(0)
    cont = re.sub(r"[^\s>]", " ", head)
    out, cur = [], head
    for w in l[len(head):].split(" "):
        if cur != head and len(cur) + 1 + len(w) > WIDTH and not BLOCK_START.match(w):
            out.append(cur)
            cur = cont + w
        else:
            cur += (" " if cur not in (head, cont) else "") + w
    return out + [cur]


def wrap(path):
    lines = Path(path).read_text().split("\n")
    long = {i for i, l in prose(lines) if len(l) > WIDTH}
    new = []
    for i, l in enumerate(lines):
        new += wrap_line(l) if i in long else [l]
    Path(path).write_text("\n".join(new))


def check(f, linked=None):
    p = os.path.join(ROOT, f)
    text = Path(p).read_text(errors="replace")
    lines = text.split("\n")
    errs = []
    n = len(lines) - (lines[-1] == "")
    if n > MAX_LINES:
        errs.append(f"{n} lines, over {MAX_LINES}: split it into an index plus {f[:-3]}/NN-slug.md parts")
    for i, l in prose(lines):
        if len(l) > WIDTH and " " in l.strip():
            errs.append(f"line {i + 1} is {len(l)} chars, over {WIDTH}: ./docs-check.py --wrap {f}")
    base = os.path.basename(f)
    if base not in FIXED_NAMES and not NAME.match(base):
        errs.append("name is not lowercase-kebab-case .md")
    body = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL).lstrip()
    if not body.startswith("# "):
        errs.append("does not open with a '# Title' line")
    for m in LINK.finditer(re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.DOTALL)):
        u = m.group(1).split("#")[0]
        if not u or re.match(r"[a-z]+:", u):
            continue
        if u.startswith("/"):
            errs.append(f"absolute link {u}: make it relative")
        elif not os.path.exists(os.path.join(os.path.dirname(p), u)):
            errs.append(f"broken link {u}")
    if linked is not None and f not in linked and base not in FIXED_NAMES - {"TODO.md"}:
        errs.append("orphan: no other .md links to it; add it to its directory's index")
    return [f"{f}: {e}" for e in errs] if f not in EXCEPT else []


def main(argv):
    do_wrap = "--wrap" in argv
    files = [os.path.relpath(os.path.abspath(a), ROOT) for a in argv if a != "--wrap"]
    linked = None
    if not files:
        files = repo_files()
        linked = set()
        for f in files:
            for m in LINK.finditer(Path(ROOT, f).read_text(errors="replace")):
                u = m.group(1).split("#")[0]
                if u and not re.match(r"[a-z]+:", u):
                    linked.add(os.path.normpath(os.path.join(os.path.dirname(f), u)))
    files = [f for f in files if f.endswith(".md") and not f.startswith(("scratchpad/", ".."))]
    if do_wrap:
        for f in files:
            wrap(os.path.join(ROOT, f))
    errs = [e for f in files for e in check(f, linked)]
    print("\n".join(errs) or f"docs-check: {len(files)} files ok", file=sys.stderr if errs else sys.stdout)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
