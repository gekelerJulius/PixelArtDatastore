#!/usr/bin/env bash
# PostToolUse hook: check an edited .md against docs/rules/docs.md; exit 2 hands the problems back to the agent.
f=$(jq -r '.tool_input.file_path // empty')
[[ $f == *.md && -f $f ]] || exit 0
out=$("$CLAUDE_PROJECT_DIR/docs-check.py" "$f" 2>&1) || { echo "$out" >&2; exit 2; }
