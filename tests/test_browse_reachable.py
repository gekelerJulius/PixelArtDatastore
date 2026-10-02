"""No functionality behind a url the reader has to know about.

`browse.py` is a tool for one person, so every filter it grew arrived as a
query parameter first and a control second - and two of them never got the
control: `?st=` and `?fam=` were live, documented nowhere, and reachable only
by typing them. This walks the source rather than the browser: for every view
that reads `args`, each parameter it branches on must also be named by a
control that view renders (`sel(...)`, `check(...)`, a literal `name="..."`),
or by a link somewhere in the app that arrives at the view with it already set
(the tag clouds in /labels are how `?tag=` and `?obj=` are reached).

Static, so it runs offline in a hundredth of a second. It cannot see a control
built somewhere it does not look; the escape hatch is REACHED_ELSEWHERE, which
costs a line naming where.
"""
import ast
import re
from pathlib import Path

# every module of the split browse (TODO entry 54, 2026-09-14), parsed as one
# tree: a link in `browse_label` reaches a filter in `browse_views`, so this
# rule is about the app and not about a file.
PAD = Path(__file__).resolve().parent.parent / "pad"
SRCS = sorted(PAD.glob("browse*.py"))

# Parameters no view declares and every page honours.
GLOBAL = {
    "p",        # pagerbar(), rendered by every paged view
    "refresh",  # refresh_btn(), in the top bar on every page
}

# The exceptions, each with the reason it is not a missing control.
REACHED_ELSEWHERE = set()

NAME_RE = re.compile(r'name="([a-z_]+)"')
LINK_RE = re.compile(r"/(\w*)\?(\w+)=")

# url path -> the view that renders it, as do_GET() dispatches them
PATHS = {"": "dash", "images": "index", "outliers": "outlier_view",
         "dupes": "dupes_view", "groups": "groups_view", "rejects": "rejects",
         "labels": "labels_view", "pairs": "pairs_view", "label": "label_view",
         "cuts": "cuts_view", "ab": "ab_view"}


def _is_args(node):
    return isinstance(node, ast.Name) and node.id == "args"


def _view_funcs(tree):
    """Every module-level function taking an `args` parameter."""
    return {f.name: f for f in tree.body
            if isinstance(f, ast.FunctionDef)
            and any(a.arg == "args" for a in f.args.args)}


def _dicts(tree):
    """Module-level `NAME = {"a": ..., "b": ...}` with string keys."""
    return {n.targets[0].id: {k.value for k in n.value.keys}
            for n in tree.body
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)
            and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
            and n.value.keys and all(isinstance(k, ast.Constant)
                                     and isinstance(k.value, str)
                                     for k in n.value.keys)}


def _links(tree):
    """`/images?obj=` anywhere in the file: what can arrive where, preset."""
    out = {}
    for n in ast.walk(tree):
        # scoped("st", ...) builds the same link with the key interpolated, so
        # the regex below cannot see it: the first argument is a SCOPES key
        # and the link always lands on the grid.
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in ("scoped", "scoped_list") and n.args
                and isinstance(n.args[0], ast.Constant)):
            out.setdefault("index", set()).add(n.args[0].value)
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            for path, param in LINK_RE.findall(n.value):
                if path in PATHS:
                    out.setdefault(PATHS[path], set()).add(param)
    return out


def _read(name, funcs, dicts, seen=()):
    """Parameters this view branches on, its `args`-taking helpers included.

    `args.get("x")` and `args["x"]`, plus the keys of a module-level dict it
    loops over to reach `args.get(k)`: SCOPES is five filters written once, and
    they are five parameters.
    """
    out = set()
    for n in ast.walk(funcs[name]):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in funcs and n.func.id not in seen):
            out |= _read(n.func.id, funcs, dicts, (*seen, name))
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "get" and _is_args(n.func.value)
                and n.args and isinstance(n.args[0], ast.Constant)):
            out.add(n.args[0].value)
        if (isinstance(n, ast.Subscript) and _is_args(n.value)
                and isinstance(n.slice, ast.Constant)):
            out.add(n.slice.value)
        if (isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
                and isinstance(n.iter.func, ast.Attribute)
                and n.iter.func.attr == "items"
                and isinstance(n.iter.func.value, ast.Name)
                and n.iter.func.value.id in dicts):
            out |= dicts[n.iter.func.value.id]
    return out


def _declared(fn, dicts):
    """Parameters this function renders a control for."""
    out = set()
    for n in ast.walk(fn):
        # a control per key of a module-level dict: a comprehension over
        # `MORE.items()` whose element writes `name="`. Only that element, so
        # the SCOPES chips (links, no input) do not count as SCOPES controls.
        if isinstance(n, (ast.GeneratorExp, ast.ListComp)):
            g = n.generators[0].iter
            writes = any(isinstance(c, ast.Constant) and isinstance(c.value, str)
                         and 'name="' in c.value for c in ast.walk(n.elt))
            if (writes and isinstance(g, ast.Call) and isinstance(g.func, ast.Attribute)
                    and g.func.attr == "items" and isinstance(g.func.value, ast.Name)
                    and g.func.value.id in dicts):
                out |= dicts[g.func.value.id]
        # sel("src", ...) / check("clean", ...): the first argument is the name
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in ("sel", "check") and n.args
                and isinstance(n.args[0], ast.Constant)):
            out.add(n.args[0].value)
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            out |= set(NAME_RE.findall(n.value))
    return out


def _reachable(name, funcs, dicts, seen=()):
    """A view's controls, plus those of any `args`-taking helper it calls.

    `index()` renders the bar for the parameters `search()` reads, so the two
    are one view as far as this rule is concerned.
    """
    out = _declared(funcs[name], dicts)
    for n in ast.walk(funcs[name]):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in funcs and n.func.id not in seen):
            out |= _reachable(n.func.id, funcs, dicts, (*seen, name))
    return out


def test_every_param_has_a_control():
    tree = ast.Module(body=[n for f in SRCS for n in ast.parse(f.read_text()).body],
                      type_ignores=[])
    funcs, dicts, links = _view_funcs(tree), _dicts(tree), _links(tree)
    # a helper is judged through its caller, which is what renders the bar
    callees = {n.func.id for f in funcs.values() for n in ast.walk(f)
               if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id in funcs and n.func.id != f.name}
    exempt = {p for _, p in REACHED_ELSEWHERE}
    missing = sorted(
        (name, p)
        for name in funcs if name not in callees
        for p in (_read(name, funcs, dicts) - GLOBAL - _reachable(name, funcs, dicts)
                  - links.get(name, set()) - exempt))
    assert not missing, (
        "query parameters with no way to reach them from the UI: "
        + ", ".join(f"{v}(?{p}=)" for v, p in missing)
        + " - give each one a control or a link, or add it to"
          " REACHED_ELSEWHERE with the reason")
