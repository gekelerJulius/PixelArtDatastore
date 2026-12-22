# Documentation rules

Read before writing or splitting any `.md` file. `./docs-check.py` checks every rule below except the second line of
rule 5; the short form is in [CLAUDE.md](../../CLAUDE.md).

1. **At most 300 lines a file.** A longer one becomes a directory: `name.md` stays as the index (title, one
   paragraph, one line per part) and the parts go in `name/NN-slug.md`, so every old link still resolves. A running
   log appends to its last part and starts a new part when that one is full.
2. **Prose wraps at 120 characters.** Tables, code blocks, headings, HTML and a lone unbreakable token (a URL) are
   exempt. `./docs-check.py --wrap FILE` rewraps a file and keeps list and quote indents.
3. **Every relative link resolves**, and none is absolute. Write links relative to the file they sit in.
4. **Names are lowercase-kebab-case `.md`**: `14he-sam3-is-not-the-objects-teacher.md`, `NN-slug.md` for a part.
   `README.md`, `SKILL.md`, `CLAUDE.md`, `AGENTS.md` and `TODO.md` keep their fixed names.
5. **Every file opens with a `# Title`**, after YAML frontmatter if it has one. The first paragraph says who reads
   it, and when ("Read before ...").
6. **No orphans.** Every file is linked from another `.md`, usually its directory's index (`README.md` or the
   parent `name.md`). A new file goes into that index in the same edit.
7. **Exceptions are listed in `EXCEPT` in `docs-check.py`, each with the owner's reason.** Nothing goes there
   without the owner's approval.

## Running the check

- `./docs-check.py` checks the whole repo, orphans included. `tests/test_docs.py` runs it in the offline suite.
- `./docs-check.py FILE...` checks only those files. The edit hook in `.claude/settings.json` runs it after every
  Write or Edit of a `.md`, and a failure comes back to the agent at once.
- `scratchpad/` is untracked and not checked.
