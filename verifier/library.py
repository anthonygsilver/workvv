"""localwiki exercise library: the `localwiki library export` output, indexed for matching.

Input is the export directory written by
  localwiki-cli library export --what exercises --solved-only --out <dir> <book ids>
(train/val/test .jsonl + manifest.json). We build our own SQLite FTS5 index next to it.

Matching = BM25 candidates, re-ranked by word containment plus *number agreement*: a match
is only confident if every number in the user's statement also appears in the exercise, so a
textbook problem with different numbers never inherits the book's answer.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .answers import flatten_latex, numbers_in, parse_answer

DEFAULT_EXPORT = Path(os.environ.get("WV_LOCALWIKI_EXPORT", Path(__file__).resolve().parent.parent / "data" / "localwiki"))
_STOP = set("""a an the of to in on at for and or is are was be by with as from that this it its into what which
how find determine calculate compute show given use using if then than when where your you assume each per
""".split())
BOOK_DOMAIN = {"physics-1": "mechanics", "physics-2": "em", "physics-3": "modern", "calculus-1": "calculus",
               "calculus-2": "calculus", "calculus-3": "calculus", "college-algebra": "algebra", "diffyqs": "ode",
               "fcla": "linear algebra", "statistics": "statistics", "finite-math": "math", "complex-analysis": "math",
               "discrete": "math", "geometry-africk": "math"}


@dataclass
class Exercise:
    id: str
    book_id: str
    number: str
    section: str
    problem: str
    answer: str
    solution: str
    license: str = ""

    @property
    def answer_text(self) -> str:
        return self.answer or self.solution

    @property
    def domain(self) -> str:
        d = BOOK_DOMAIN.get(self.book_id, "math")
        if self.book_id == "physics-2":
            ch = _chapter(self.section)
            d = "thermo" if ch is not None and ch <= 4 else "em"
        elif self.book_id == "physics-3":
            ch = _chapter(self.section)
            d = "optics" if ch is not None and ch <= 4 else "modern"
        elif self.book_id == "physics-1":
            ch = _chapter(self.section)
            d = "waves" if ch is not None and ch >= 16 else "mechanics"
        return d

    def __repr__(self) -> str:
        return f"Exercise({self.book_id} {self.number})"


def _chapter(section: str) -> int | None:
    m = re.match(r"\s*(\d+)\.", section or "")
    return int(m.group(1)) if m else None


def words(text: str) -> list[str]:
    flat = flatten_latex(text).lower()
    return [w for w in re.findall(r"[a-zα-ω]{2,}", flat) if w not in _STOP]


_MATH_WORDS = {"sin", "cos", "tan", "sec", "csc", "cot", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
               "log", "ln", "lim", "sqrt", "exp", "int", "sum", "frac", "pi", "theta", "infty"}


def math_key(text: str) -> str:
    """Compact normalized form of the math in a statement, for symbol-only problems. The same
    normalization is applied to the book's LaTeX and to hand-typed text, so `find y' = 3x + xy`
    and `Find \\(y'=3x+xy\\)` give the same key: English words go, math stays."""
    t = (text or "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("−", "-")
    t = re.sub(r"\\(?:left|right|displaystyle|,|;|!|quad|\(|\)|\[|\])", " ", t).replace("$", " ")
    t = re.sub(r"\\(?:text|mathrm|operatorname)\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\([A-Za-z]+)", lambda m: " " + m.group(1) + " ", t)
    t = re.sub(r"[A-Za-z]{3,}", lambda m: m.group(0) if m.group(0).lower() in _MATH_WORDS else " ", t)
    return re.sub(r"[\s{}.,;:?!]", "", t).lower()


def match_numbers(text: str) -> Counter:
    """Every number written anywhere in the statement, exponents / denominators / limits / matrix
    entries included: those are exactly what makes two exercises different problems."""
    t = (text or "").replace("−", "-")
    out = Counter()
    for m in re.finditer(r"\d+(?:\.\d+)?", t):
        out[_num_key(float(m.group(0)))] += 1
    return out


def math_tokens(text: str) -> list[str]:
    return ["m" + t for t in re.findall(r"[a-z]+|\d+", math_key(text))]


@dataclass
class Match:
    exercise: Exercise
    score: float           # combined text score (0..1)
    containment: float     # share of the user's words found in the exercise
    numbers_ok: bool       # every number the user wrote appears in the exercise
    confident: bool = False

    def __repr__(self) -> str:
        return f"Match({self.exercise!r}, score={self.score:.2f}, numbers_ok={self.numbers_ok}, confident={self.confident})"


def _num_key(v: float) -> str:
    if v == 0:
        return "0"
    return f"{v:.6g}"


class Library:
    def __init__(self, export_dir: str | Path | None = None, index_path: str | Path | None = None):
        self.export_dir = Path(export_dir or DEFAULT_EXPORT)
        self.index_path = Path(index_path or (self.export_dir / "index.db"))
        self._db: sqlite3.Connection | None = None

    # ------------------------------------------------------------------ index
    def available(self) -> bool:
        return (self.export_dir / "manifest.json").exists()

    def _sources(self) -> list[Path]:
        return sorted(self.export_dir.glob("*.jsonl"))

    def ensure_index(self) -> sqlite3.Connection:
        if self._db is not None:
            return self._db
        if not self.available():
            raise FileNotFoundError(f"no localwiki export in {self.export_dir}")
        newest = max(p.stat().st_mtime for p in self._sources())
        stale = not self.index_path.exists() or self.index_path.stat().st_mtime < newest
        db = sqlite3.connect(self.index_path)
        if stale:
            self._build(db)
        self._db = db
        return db

    def _build(self, db: sqlite3.Connection) -> None:
        db.executescript("""
            DROP TABLE IF EXISTS ex; DROP TABLE IF EXISTS exfts;
            CREATE TABLE ex(rid INTEGER PRIMARY KEY, id TEXT, book_id TEXT, number TEXT, section TEXT,
                            problem TEXT, answer TEXT, solution TEXT, license TEXT, nums TEXT, mkey TEXT);
            CREATE VIRTUAL TABLE exfts USING fts5(body, tokenize="unicode61 remove_diacritics 2");
        """)
        rows = []
        for p in self._sources():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    prob = r.get("problem", "")
                    nums = sorted(match_numbers(prob).elements())
                    body = " ".join(words(prob) + math_tokens(prob))
                    rows.append((r.get("id"), r.get("book_id"), r.get("number"), r.get("section"), prob,
                                 r.get("answer", ""), r.get("solution", ""), r.get("license", ""), " ".join(nums),
                                 math_key(prob), body))
        for i, row in enumerate(rows, 1):
            db.execute("INSERT INTO ex VALUES (?,?,?,?,?,?,?,?,?,?,?)", (i,) + row[:10])
            db.execute("INSERT INTO exfts(rowid, body) VALUES (?,?)", (i, row[10]))
        db.commit()

    def count(self) -> int:
        return self.ensure_index().execute("SELECT COUNT(*) FROM ex").fetchone()[0]

    def _exercise(self, row) -> Exercise:
        return Exercise(row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8])

    def by_id(self, ex_id: str) -> Exercise | None:
        row = self.ensure_index().execute("SELECT * FROM ex WHERE id=?", (ex_id,)).fetchone()
        return self._exercise(row) if row else None

    def all_ids(self) -> list[str]:
        return [r[0] for r in self.ensure_index().execute("SELECT id FROM ex ORDER BY rid")]

    # ------------------------------------------------------------------ matching
    def candidates(self, statement: str, limit: int = 40) -> list[tuple]:
        db = self.ensure_index()
        toks = list(dict.fromkeys(words(statement) + math_tokens(statement)))
        if not toks:
            return []
        q = " OR ".join(f'"{w}"' for w in toks[:80])
        return db.execute(f"SELECT ex.*, bm25(exfts) AS s FROM exfts JOIN ex ON ex.rid = exfts.rowid "
                          f"WHERE exfts MATCH ? ORDER BY s LIMIT {int(limit)}", (q,)).fetchall()

    def match(self, statement: str, k: int = 5) -> list[Match]:
        from difflib import SequenceMatcher
        uw = set(words(statement))
        ukey = math_key(statement)
        unums = match_numbers(statement)
        mathy = len(uw) < 3          # symbol-only problem: compare the math itself
        out = []
        for row in self.candidates(statement):
            ex = self._exercise(row)
            ew = set(words(ex.problem))
            enums = Counter(row[9].split()) if row[9] else Counter()
            if mathy:
                containment = coverage = SequenceMatcher(None, ukey, row[10] or "").ratio()
            else:
                if not ew:
                    continue
                inter = len(uw & ew)
                containment, coverage = inter / len(uw), inter / len(ew)
            score = 0.75 * containment + 0.25 * coverage
            # numbers: every number the user wrote, as many times as written, must be in the exercise;
            # if the user typed (nearly) the whole problem, the numbers must be exactly the same
            numbers_ok = not (unums - enums) and (coverage < 0.8 or unums == enums or not unums)
            if unums and enums:
                score += 0.1 * (sum((unums & enums).values()) / sum(unums.values())) - 0.1
            out.append(Match(ex, score, containment, numbers_ok))
        out.sort(key=lambda m: -m.score)
        out = out[:k]
        if out:
            best = out[0]
            twins = [m for m in out[1:] if _same_problem(m.exercise, best.exercise)]
            rivals = [m for m in out[1:] if m not in twins and m.numbers_ok]  # wrong numbers: not a rival
            runner = rivals[0].score if rivals else 0.0
            exact_nums = bool(unums) and sum(unums.values()) >= 2 and unums == Counter(
                {k: v for k, v in Counter(_ex_nums(best)).items()})
            need = 0.92 if mathy else (0.6 if exact_nums else (0.8 if unums else 0.9))
            best.confident = (best.containment >= need and best.numbers_ok and best.score - runner >= 0.04
                              and all(_same_answers(t.exercise, best.exercise) for t in twins))
        return out

    def best(self, statement: str) -> Match | None:
        ms = self.match(statement, k=3)
        return ms[0] if ms and ms[0].confident else None

    def similar(self, statement: str, k: int = 2, exclude: str | None = None, domain: str | None = None) -> list[Exercise]:
        """Closest solved exercises with a numeric answer, for few-shot context (never the matched one)."""
        out = []
        for m in self.match(statement, k=25):
            ex = m.exercise
            if ex.id == exclude or (domain and ex.domain != domain and not _close_domain(ex.domain, domain)):
                continue
            if not ex.solution and not ex.answer:
                continue
            if not any(p.quantities for p in parse_answer(ex.answer_text)):
                continue
            out.append(ex)
            if len(out) >= k:
                break
        return out


def _ex_nums(m: Match) -> list[str]:
    return list(match_numbers(m.exercise.problem).elements())


def _same_problem(a: Exercise, b: Exercise) -> bool:
    return words(a.problem) == words(b.problem) and math_key(a.problem) == math_key(b.problem)


def _same_answers(a: Exercise, b: Exercise) -> bool:
    """Textbooks repeat exercises; a repeated one is only usable if the stored answers agree."""
    qa = [q.si for p in parse_answer(a.answer_text) for q in p.quantities]
    qb = [q.si for p in parse_answer(b.answer_text) for q in p.quantities]
    if not qa or not qb:
        return True
    return len(qa) == len(qb) and all(abs(x - y) <= 1e-6 * max(1.0, abs(x)) for x, y in zip(qa, qb))


def _close_domain(a: str, b: str) -> bool:
    phys = {"mechanics", "waves", "thermo", "em", "optics", "modern", "physics"}
    return a in phys and b in phys
