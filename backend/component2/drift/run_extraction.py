"""
Part A, step 2: run the decision extractors over the stored activities, save what they find, and compare them.

For every code activity (notebook code cells, and the lines each commit added to .py files) this runs
    ast    extract_ast.py   what the code DOES (syntax tree)
    regex  mentions.py      which WORDS appear   (the layer detect_drift uses today)
on the same code, and saves both to `decision_extractions` / `decision_runs` (Supabase when DATABASE_URL is set).
Markdown cells and non-Python files are skipped (R files: regex only). Then it prints how much each covers and where
they disagree. There is no human truth yet, so this is a coverage and disagreement check, NOT an accuracy figure:
the field-level precision / recall comes from the gold set (next step).

Run from backend:
    python -m component2.drift.run_extraction --dry-run          (read only: just the report)
    python -m component2.drift.run_extraction                    (also saves the rows)
    python -m component2.drift.run_extraction --team <team_id> --limit 500
"""
import argparse
import json
from collections import Counter, defaultdict

from component2.db import connect, save_decisions
from component2.drift.extract_ast import code_of_activity, extract_decisions
from component2.drift.mentions import find_mentions

CODE_SOURCES = ("notebook_cell", "code_change")
FIELDS = ("target", "algorithm", "metric")
R_EXTENSIONS = {"r", "rmd"}


def classify(source, meta):
    """-> 'python' | 'r' | 'skip' for one activity."""
    if (meta.get("cell_type") or "code") != "code":
        return "skip"
    path = (meta.get("file") or meta.get("notebook") or "").lower()
    ext = path.rsplit(".", 1)[-1] if "." in path else ""
    if source == "code_change" and ext in R_EXTENSIONS:
        return "r"
    return "python"


def regex_decisions(code):
    return [{"field": f, "value": v, "raw": v, "count": 1}
            for f, counter in find_mentions(code).items() for v in counter]


def run(conn, team=None, limit=None):
    """-> {activity_id: {"kind", "source", "ast": Extraction | None, "regex": [decision dicts]}}"""
    sql = "SELECT activity_id, source, text, meta FROM activities WHERE source IN (?, ?)"
    params = list(CODE_SOURCES)
    if team:
        sql += " AND team_id = ?"
        params.append(team)
    sql += " ORDER BY activity_id" + (f" LIMIT {int(limit)}" if limit else "")
    out = {}
    for aid, source, text, meta in conn.execute(sql, params).fetchall():
        kind = classify(source, json.loads(meta or "{}"))
        code = code_of_activity(text) if source == "code_change" else text
        out[aid] = {"kind": kind, "source": source,
                    "ast": extract_decisions(code) if kind == "python" else None,
                    "regex": regex_decisions(code) if kind != "skip" else []}
    return out


def to_rows(results):
    ast_rows, regex_rows = [], []
    for aid, r in results.items():
        if r["kind"] == "skip":
            continue
        if r["ast"] is not None:
            ast_rows.append((aid, r["ast"].status, [d.as_dict() for d in r["ast"].decisions]))
        regex_rows.append((aid, "ok", r["regex"]))
    return ast_rows, regex_rows


def report(results):
    used = {a: r for a, r in results.items() if r["kind"] != "skip"}
    print(f"\n{len(results)} code activities, {len(results) - len(used)} skipped (markdown cells), "
          f"{sum(r['kind'] == 'r' for r in used.values())} R (regex only)")
    print("\nHow the AST layer read each Python activity:")
    status = defaultdict(Counter)
    for r in used.values():
        if r["ast"] is not None:
            status[r["source"]][r["ast"].status] += 1
    for source, counts in status.items():
        total = sum(counts.values())
        print(f"  {source:<14}" + "  ".join(f"{k} {v} ({v / total:.0%})" for k, v in counts.most_common()))

    py = {a: r for a, r in used.items() if r["ast"] is not None}
    print(f"\nActivities where each layer found something ({len(py)} Python activities):")
    print(f"  {'decision':<10}{'regex':>8}{'ast':>8}{'both':>8}{'either':>8}{'cascade':>9}")
    only_regex, only_ast = defaultdict(Counter), defaultdict(Counter)
    for f in FIELDS:
        n_re = n_as = n_both = n_either = n_cascade = 0
        for r in py.values():
            re_v = {d["value"] for d in r["regex"] if d["field"] == f}
            as_v = {d.value for d in r["ast"].decisions if d.field == f}
            parsed = r["ast"].status in ("ok", "repaired", "partial")
            n_re += bool(re_v)
            n_as += bool(as_v)
            n_both += bool(re_v and as_v)
            n_either += bool(re_v or as_v)
            n_cascade += bool(as_v if parsed else re_v)          # AST when the code parsed, else the regex layer
            if re_v and as_v:
                only_regex[f].update(re_v - as_v)
                only_ast[f].update(as_v - re_v)
        print(f"  {f:<10}{n_re:>8}{n_as:>8}{n_both:>8}{n_either:>8}{n_cascade:>9}")

    print("\nWhere they disagree, on activities where BOTH found something (value: activities):")
    for f in FIELDS:
        print(f"  {f}: regex only  {dict(only_regex[f].most_common(6))}")
        print(f"  {' ' * len(f)}  ast only    {dict(only_ast[f].most_common(6))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", help="only this team_id")
    ap.add_argument("--limit", type=int, help="only the first N code activities (by id)")
    ap.add_argument("--dry-run", action="store_true", help="report only, save nothing")
    args = ap.parse_args()

    conn = connect(create_tables=not args.dry_run)
    print(f"Database: {'PostgreSQL (DATABASE_URL)' if conn.is_postgres else 'local SQLite'}"
          f"{'  [dry run: nothing is saved]' if args.dry_run else ''}")
    results = run(conn, args.team, args.limit)
    report(results)
    if not args.dry_run:
        ast_rows, regex_rows = to_rows(results)
        save_decisions(conn, "ast", ast_rows)
        save_decisions(conn, "regex", regex_rows)
        print(f"\nSaved: {len(ast_rows)} activities for 'ast', {len(regex_rows)} for 'regex' "
              f"(tables decision_extractions, decision_runs).")
    conn.close()


if __name__ == "__main__":
    main()
