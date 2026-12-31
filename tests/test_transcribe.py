import math

from verifier.transcribe import analyse, apply_alternative, kind_of


def lp(tok, p, alts=()):
    tops = [{"token": tok, "logprob": math.log(p)}] + [{"token": t, "logprob": math.log(q)} for t, q in alts]
    return {"token": tok, "logprob": math.log(p), "top_logprobs": tops}


def test_alternatives_for_split_command_and_digit():
    # "\frac{\nu^2}{5}" as the model tokenizes it: "\" "frac" "{\" "nu" "^" "2" "}{" "5" "}"
    toks = [lp("\\", .99), lp("frac", .999), lp("{\\", .99), lp("nu", .62, [("mu", .30), (" nu", .05)]),
            lp("^", .97), lp("2", .99), lp("}{", .99), lp("5", .55, [("S", .25), ("s", .12)]), lp("}", .99)]
    text = "".join(t["token"] for t in toks)
    latex, conf, alts = analyse(text, toks)
    assert latex == r"\frac{\nu^2}{5}"
    assert abs(conf - 0.55) < 1e-6
    a_nu = next(a for a in alts if latex[a["start"]:a["end"]] == r"\nu")
    assert [o["latex"] for o in a_nu["options"]] == [r"\mu"]          # " nu" (a stray space) is not offered
    a_5 = next(a for a in alts if latex[a["start"]:a["end"]] == "5")
    assert [o["latex"] for o in a_5["options"]] == ["S", "s"]
    assert apply_alternative(latex, a_nu["start"], a_nu["end"], r"\mu") == r"\frac{\mu^2}{5}"


def test_equivalent_alternatives_do_not_lower_confidence():
    toks = [lp("x", .99), lp(" =", .5, [("=", .48)]), lp(" 3", .99)]
    latex, conf, alts = analyse("".join(t["token"] for t in toks), toks)
    assert latex == "x = 3" and conf > 0.95 and not alts


def test_delimiters_stripped_and_offsets_kept():
    toks = [lp("$", .9), lp("a", .6, [("o", .3)]), lp("$", .99)]
    latex, conf, alts = analyse("$a$", toks)
    assert latex == "a" and alts and alts[0]["start"] == 0 and alts[0]["options"][0]["latex"] == "o"


def test_kind():
    assert kind_of(r"\boxed{a = 3 m/s^2}") == "answer"
    assert kind_of(r"\text{so the block slows down}") == "prose"
    assert kind_of(r"F = m a") == "equation"
    assert kind_of(r"2x + 3") == "expression"
