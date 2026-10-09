"""Render RPC JSONL frames as readable text for the unattended backlog run.

Reads one JSON object per line on stdin, prints the parts a person wants:
goal state, turn boundaries, the assistant's text, its tool calls, and each
tool result truncated. Frames that carry nothing a reader cares about
(autocomplete updates, cost notices, widget requests) are dropped.
"""
import json
import sys


def short(text, limit=200):
    text = text.replace("\n", " ")
    return text[:limit] + "…" if len(text) > limit else text


for line in sys.stdin:
    try:
        o = json.loads(line)
    except Exception:
        continue
    kind = o.get("type")
    if kind == "ready":
        print("[omp ready]", flush=True)
    elif kind == "response":
        verdict = "ok" if o.get("success") else "FAIL"
        print(f"[{o.get('command')}] {verdict}", flush=True)
    elif kind == "goal_updated":
        g = o["goal"]
        print(f"goal {g['status']}, {g['tokensUsed']} tokens, {short(g['objective'], 70)}", flush=True)
    elif kind == "turn_start":
        print("— turn —", flush=True)
    elif kind == "turn_end":
        for b in (o.get("message") or {}).get("content") or []:
            btype = b.get("type")
            if btype == "text":
                print(b["text"], flush=True)
            elif btype == "thinking":
                print("[think] " + short(b.get("thinking", ""), 160), flush=True)
            elif btype == "toolCall":
                print("→ " + str(b.get("name")) + " " + short(json.dumps(b.get("arguments")), 150), flush=True)
    elif kind == "message_end":
        m = o.get("message") or {}
        if m.get("role") == "toolResult":
            body = "".join(b.get("text", "") for b in (m.get("content") or []) if b.get("type") == "text")
            print("← " + str(m.get("toolName")) + ": " + short(body), flush=True)
    elif kind == "prompt_result":
        print("prompt " + str(o.get("status")), flush=True)
    elif kind == "session_settled":
        print("session settled", flush=True)
