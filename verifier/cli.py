"""CLI for the checker core (step 1) and reference builder (step 2).

  python -m verifier setup "A 2.0 kg block ..." --out p.json     # extract + confirm the setup
  python -m verifier check  --problem p.json lines.txt [--json]
  python -m verifier repl   --problem p.json
  python -m verifier repl   --text "A 2.0 kg block ..."          # setup + confirm, then work
  python -m verifier reference --problem p.json                  # dev: build report (counts only)

By default the reference is built from the localwiki export (data/localwiki) and, when a local
Ollama server is running, from the local model. --reference r.json (dev/test) loads one instead.
Nothing from a reference is ever printed.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading

from .engine import Session
from .library import Library
from .llm import DEFAULT_MODEL, LLMError, OllamaClient
from .log import SessionLog
from .model import Given, Problem, Reference
from .reference import ReferenceBuilder
from .render import render_text

REPL_HELP = """type a LaTeX line to append it.  commands:
  :ins N <latex>   insert before line N        :edit N <latex>  re-transcription of line N
  :fix N <latex>   your correction of line N   :del N           scribble out line N
  :ign N           toggle scratch/ignore       :show            list all transcriptions
  :w  toggle watch line   :t  toggle transcription   :q  quit"""


# --------------------------------------------------------------------------- problem
def _problem_from_flags(args) -> Problem:
    givens = []
    for g in args.given or []:
        sym, _, rest = g.partition("=")
        parts = rest.strip().split(None, 1)
        value = parts[0] if parts else None
        unit = parts[1] if len(parts) > 1 else None
        givens.append(Given(sym.strip(), value if value not in ("?", "") else None, unit))
    return Problem(args.statement or "", givens, args.target, args.domain or "math", args.relation or [], args.start)


def _client(args) -> OllamaClient | None:
    if getattr(args, "no_llm", False):
        return None
    c = OllamaClient()
    return c if c.available() else None


def _confirm(draft, inp=input) -> Problem:
    """Show the extracted setup; the user edits and confirms. Nothing is checked before this."""
    p = draft.problem
    warn = {}
    for i, msg in draft.warnings:
        warn.setdefault(i, []).append(msg)
    while True:
        print(f"\nstatement: {p.statement}")
        print(f"domain:    {p.domain}")
        print(f"target:    {p.target}")
        for i, g in enumerate(p.givens):
            flag = "   <- " + "; ".join(warn[i]) if i in warn else ""
            print(f"  [{i + 1}] {g.symbol} = {g.value if g.value is not None else '(symbolic)'} {g.unit or ''}{flag}")
        if p.relations:
            print("relations: " + "; ".join(p.relations))
        if p.start:
            print(f"start:     {p.start}")
        print("enter = confirm | g N sym=value unit | g+ sym=value unit | g- N | target X | domain D")
        cmd = inp("setup» ").strip()
        if not cmd:
            return p
        try:
            if cmd.startswith("g+ "):
                p.givens.append(_given(cmd[3:]))
            elif cmd.startswith("g- "):
                p.givens.pop(int(cmd[3:]) - 1)
                warn = {}
            elif cmd.startswith("g "):
                num, rest = cmd[2:].split(None, 1)
                p.givens[int(num) - 1] = _given(rest)
                warn.pop(int(num) - 1, None)
            elif cmd.startswith("target "):
                p.target = cmd[7:].strip()
            elif cmd.startswith("domain "):
                p.domain = cmd[7:].strip()
        except (ValueError, IndexError):
            print("  ?")


def _given(text: str) -> Given:
    sym, _, rest = text.partition("=")
    parts = rest.strip().split(None, 1)
    value = parts[0] if parts and parts[0] not in ("?", "") else None
    return Given(sym.strip(), value, parts[1] if len(parts) > 1 else None)


def _problem(args) -> Problem:
    if args.problem:
        return Problem.load(args.problem)
    if getattr(args, "text", None):
        from .setup import extract
        client = _client(args)
        if client is None:
            raise SystemExit("setup from text needs a local model server (Ollama on 127.0.0.1:11434); "
                             "or pass --problem / --given")
        return _confirm(extract(args.text, client, args.model))
    return _problem_from_flags(args)


# --------------------------------------------------------------------------- reference
def _builder(args) -> ReferenceBuilder | None:
    lib = Library(args.library) if args.library else Library()
    lib = lib if lib.available() else None
    client = _client(args)
    if lib is None and client is None:
        return None
    return ReferenceBuilder(client, lib, model=args.model)


def _session(args, *, background: bool) -> Session:
    prob = _problem(args)
    if args.reference:
        return Session(prob, Reference.load(args.reference))
    sess = Session(prob)
    b = None if args.no_reference else _builder(args)
    if b is None:
        return sess
    if not background:
        sess.set_reference(b.build(sess))
        return sess
    sess.set_reference(None, state="preparing")

    def run():
        try:
            ref = b.build(sess)
        except Exception:  # never let a builder crash the session
            ref = None
        sess.set_reference(ref)
        print(f"\n  (reference {'ready: ' + ref.trust if ref else 'unavailable'})\n» ", end="", flush=True)
    threading.Thread(target=run, daemon=True).start()
    return sess


def _line_id(sess: Session, display_no: int) -> str | None:
    for r in sess.results:
        if r.no == display_no:
            return r.line.id
    return None


def _pos_before(sess: Session, display_no: int) -> tuple:
    rs = sess.results
    idx = display_no - 1
    if idx <= 0:
        p = rs[0].line.pos if rs else (0, 0, 1.0)
        return (p[0], p[1], p[2] - 1.0)
    a, b = rs[idx - 1].line.pos, rs[idx].line.pos if idx < len(rs) else None
    if b is None:
        return (a[0], a[1], a[2] + 1.0)
    return (a[0], a[1], (a[2] + b[2]) / 2.0)


# --------------------------------------------------------------------------- commands
def cmd_setup(args) -> int:
    from .setup import extract
    client = _client(args)
    if client is None:
        print("needs a local model server (Ollama on 127.0.0.1:11434)", file=sys.stderr)
        return 2
    prob = _confirm(extract(args.text_pos, client, args.model))
    data = {"statement": prob.statement, "domain": prob.domain, "target": prob.target,
            "givens": [g.__dict__ for g in prob.givens], "relations": prob.relations, "start": prob.start}
    out = json.dumps(data, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out + "\n")
        print(f"saved {args.out}")
    else:
        print(out)
    return 0


def cmd_reference(args) -> int:
    sess = Session(_problem(args))
    b = _builder(args)
    if b is None:
        print("no localwiki export and no local model server: nothing to build from")
        return 2
    ref = b.build(sess)
    r = b.report
    print(f"trust={r.trust}  wiki_match={r.wiki_match}  wiki_used={r.wiki_used}  samples={r.samples}  "
          f"valid={r.valid}  agreeing={r.agreeing}  milestones={r.milestones}  {r.seconds:.1f}s"
          + (f"  error={r.error}" if r.error else ""))
    return 0 if ref is not None else 1


def cmd_check(args) -> int:
    sess = _session(args, background=False)
    log = SessionLog(sess) if args.log else None
    lines = [l.rstrip("\n") for l in open(args.lines, encoding="utf-8")] if args.lines else sys.stdin.read().splitlines()
    out = []
    n = 0
    for l in lines:
        if not l.strip() or l.lstrip().startswith("#"):
            continue
        ro = sess.upsert_line(f"l{n}", l, (0, 0, float(n)))
        n += 1
        if log:
            log.update()
        if not args.json:
            print(f"> {l}")
            print("  " + render_text(ro, show_watch=True, show_transcript=False).replace("\n", "\n  "))
    if args.json:
        ro = sess.readout()
        for r in sess.results:
            out.append({"line": r.no, "latex": r.line.latex, "verdict": r.verdict, "repaired": r.repaired,
                        "via_ecf": r.via_ecf, "slip": r.slip, "k": r.k,
                        "units": bool(r.units), "unphysical": bool(r.unphysical), "answer": r.answer})
        print(json.dumps({"lines": out, "confidence": round(ro.confidence, 3), "completion": ro.completion,
                          "flags": ro.flag_lines()}, indent=1, ensure_ascii=False))
    if log:
        log.close()
    return 0


def cmd_repl(args) -> int:
    sess = _session(args, background=True)
    log = SessionLog(sess) if args.log else None
    show_t = True
    n = 0
    print(REPL_HELP)
    while True:
        try:
            raw = input("» ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not raw:
            continue
        ro = None
        try:
            if raw == ":q":
                break
            elif raw == ":w":
                sess.show_watch = not sess.show_watch
                ro = sess.recompute()
            elif raw == ":t":
                show_t = not show_t
                ro = sess.readout()
            elif raw == ":show":
                for t in sess.readout().transcripts:
                    print(f"  L{t.line_no}  {t.latex}" + ("  (yours)" if t.source == "user" else ""))
                continue
            elif raw.startswith((":ins ", ":edit ", ":fix ", ":del ", ":ign ")):
                cmd, rest = raw.split(None, 1)
                num, _, latex = rest.partition(" ")
                no = int(num)
                lid = _line_id(sess, no)
                if cmd == ":ins":
                    ro = sess.upsert_line(f"l{n}", latex, _pos_before(sess, no))
                    n += 1
                elif lid is None:
                    print(f"  no line L{no}")
                    continue
                elif cmd == ":edit":
                    ro = sess.upsert_line(lid, latex)
                elif cmd == ":fix":
                    before = sess.lines[lid].latex
                    ro = sess.correct_line(lid, latex)
                    if log:
                        log.correction(lid, before, latex)
                elif cmd == ":del":
                    ro = sess.delete_line(lid)
                else:
                    ro = sess.ignore_line(lid, not sess.lines[lid].ignored)
            elif raw.startswith(":"):
                print(REPL_HELP)
                continue
            else:
                last = max((l.pos for l in sess.lines.values()), default=(0, 0, -1.0))
                ro = sess.upsert_line(f"l{n}", raw, (last[0], last[1], last[2] + 1.0))
                n += 1
        except ValueError:
            print(REPL_HELP)
            continue
        if log:
            log.update()
        print(render_text(ro, show_watch=sess.show_watch, show_transcript=show_t))
    if log:
        log.close()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="verifier", description="Work verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "repl", "reference", "setup"):
        p = sub.add_parser(name)
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--no-llm", action="store_true", help="don't use the local model server")
        if name == "setup":
            p.add_argument("text_pos", metavar="TEXT", help="problem text")
            p.add_argument("--out", help="write the confirmed problem JSON here")
            continue
        p.add_argument("--problem", help="confirmed problem JSON")
        p.add_argument("--text", help="problem text: extract the setup, confirm it, then go")
        p.add_argument("--library", help="localwiki export dir (default data/localwiki)")
        p.add_argument("--statement")
        p.add_argument("--domain")
        p.add_argument("--target")
        p.add_argument("--start", help="expression the work starts from")
        p.add_argument("--given", action="append", help='"symbol=value unit" (value ? for symbolic)')
        p.add_argument("--relation", action="append", help="equation stated by the problem")
        if name != "reference":
            p.add_argument("--reference", help="(dev/test) reference JSON; never printed")
            p.add_argument("--no-reference", action="store_true", help="checks only, no reference")
            p.add_argument("--log", action="store_true", help="log the session to local SQLite")
        if name == "check":
            p.add_argument("lines", nargs="?", help="file with one LaTeX line per line (default stdin)")
            p.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        return {"check": cmd_check, "repl": cmd_repl, "reference": cmd_reference, "setup": cmd_setup}[args.cmd](args)
    except LLMError as e:
        print(f"local model error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
