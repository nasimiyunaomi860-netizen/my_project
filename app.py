#!/usr/bin/env python3
"""
Interlinear Glossing Tool - LING 412 / ENGL 416 Task 7 Capstone Prototype
Single-file version. Pipeline: tokenise (Task 1) -> morphology (Task 2) -> POS (Task 3).

Usage:
    python glossing_tool.py "Watoto wanasoma vitabu."
    python glossing_tool.py -i            (interactive)
    python glossing_tool.py --eval        (accuracy on built-in gold data)
    python glossing_tool.py "..." --json
Edit the DATA section to use your own language.
"""
import argparse
import json
import re
import unicodedata
from dataclasses import dataclass

# ============================== DATA ==============================
DATA = {
    "subject": {"ni": "1SG", "u": "2SG", "a": "3SG", "tu": "1PL", "m": "2PL", "wa": "3PL"},
    "tense": {"na": "PRES", "li": "PST", "ta": "FUT", "me": "PERF"},
    "object": {"ni": "1SG.OBJ", "ku": "2SG.OBJ", "m": "3SG.OBJ", "tu": "1PL.OBJ", "wa": "3PL.OBJ"},
    "verb_roots": {"som": "read", "pend": "love", "on": "see", "andik": "write",
                   "nunu": "buy", "pik": "cook", "imb": "sing"},
    "final_vowels": {"a": "FV"},
    "noun_prefixes": {"m": "1", "mw": "1", "wa": "2", "ki": "7", "vi": "8"},
    "noun_stems": {"toto": "child", "tu": "person", "tabu": "book", "pishi": "cook", "kombe": "cup"},
    "function_words": {"leo": ["today", "ADV"], "sana": ["very", "ADV"], "hapa": ["here", "ADV"],
                       "na": ["and", "CONJ"], "kesho": ["tomorrow", "ADV"]},
}

# token, segmentation, gloss, POS  (blank entry = sentence break)
GOLD = """
watoto|wa-toto|2-child|NOUN
wanasoma|wa-na-som-a|3PL.SUBJ-PRES-read-FV|VERB
vitabu|vi-tabu|8-book|NOUN
.|.|.|PUNCT

mtoto|m-toto|1-child|NOUN
anapenda|a-na-pend-a|3SG.SUBJ-PRES-love-FV|VERB
kitabu|ki-tabu|7-book|NOUN
.|.|.|PUNCT

ninapenda|ni-na-pend-a|1SG.SUBJ-PRES-love-FV|VERB
kitabu|ki-tabu|7-book|NOUN
leo|leo|today|ADV
.|.|.|PUNCT

mpishi|m-pishi|1-cook|NOUN
alimpenda|a-li-m-pend-a|3SG.SUBJ-PST-3SG.OBJ-love-FV|VERB
mtoto|m-toto|1-child|NOUN
.|.|.|PUNCT

tutaona|tu-ta-on-a|1PL.SUBJ-FUT-see-FV|VERB
watu|wa-tu|2-person|NOUN
sana|sana|very|ADV
.|.|.|PUNCT

daktari|daktari|doctor|NOUN
anasoma|a-na-som-a|3SG.SUBJ-PRES-read-FV|VERB
kitabu|ki-tabu|7-book|NOUN
.|.|.|PUNCT
"""

# ===================== TASK 1: PRE-PROCESSING =====================
TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*|\d+|[^\w\s]", re.UNICODE)


def normalise(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def tokenise(text):
    return TOKEN_RE.findall(normalise(text))


def is_word(tok):
    return tok[:1].isalpha()


# ======================= TASK 2: MORPHOLOGY =======================
@dataclass(frozen=True)
class Morph:
    form: str
    gloss: str
    kind: str


@dataclass
class Analysis:
    token: str
    morphs: list
    pos: str
    score: float
    alternatives: int = 0

    def segmented(self):
        return "-".join(m.form for m in self.morphs)

    def glossed(self):
        return "-".join(m.gloss for m in self.morphs)


class Analyzer:
    """Verbs: SUBJ -> TENSE -> [OBJ] -> ROOT -> FV (finite-state template).
       Nouns: CLASS-PREFIX -> STEM."""

    def __init__(self, d=DATA):
        self.d = d

    def analyse(self, token):
        t = token.lower()
        res = []
        fw = self.d["function_words"]
        if t in fw:
            res.append(Analysis(token, [Morph(t, fw[t][0], "FUNC")], fw[t][1], 3.0))
        res += self._verb(token, t) + self._noun(token, t)
        if not res:
            res.append(Analysis(token, [Morph(t, "?", "UNK")], "UNK", 0.0))
        res.sort(key=lambda a: -a.score)
        for a in res:
            a.alternatives = len(res) - 1
        return res

    def _verb(self, token, t):
        d, out = self.d, []
        for sf, sg in d["subject"].items():
            if not t.startswith(sf):
                continue
            r1 = t[len(sf):]
            for tf, tg in d["tense"].items():
                if not r1.startswith(tf):
                    continue
                r2 = r1[len(tf):]
                for of, og in [("", None)] + list(d["object"].items()):
                    if not r2.startswith(of):
                        continue
                    r3 = r2[len(of):]
                    for root, rg in d["verb_roots"].items():
                        if not r3.startswith(root):
                            continue
                        fv = r3[len(root):]
                        if fv not in d["final_vowels"]:
                            continue
                        m = [Morph(sf, sg + ".SUBJ", "SUBJ"), Morph(tf, tg, "TENSE")]
                        if og:
                            m.append(Morph(of, og, "OBJ"))
                        m += [Morph(root, rg, "ROOT"), Morph(fv, d["final_vowels"][fv], "FV")]
                        out.append(Analysis(token, m, "VERB", 2.0 - (0.1 if og else 0)))
        return out

    def _noun(self, token, t):
        out = []
        for pf, pg in self.d["noun_prefixes"].items():
            if t.startswith(pf):
                stem = t[len(pf):]
                if stem in self.d["noun_stems"]:
                    out.append(Analysis(token, [Morph(pf, pg, "PREFIX"),
                                                Morph(stem, self.d["noun_stems"][stem], "STEM")],
                                        "NOUN", 2.0))
        return out


# ========================= TASK 3: POS ===========================
BONUS = {("START", "NOUN"): 0.2, ("START", "PRON"): 0.2, ("NOUN", "VERB"): 0.3,
         ("VERB", "NOUN"): 0.2, ("VERB", "ADV"): 0.2, ("NOUN", "ADV"): 0.1}


def tag(candidate_lists):
    prev, chosen = "START", []
    for cands in candidate_lists:
        best = max(cands, key=lambda a: a.score + BONUS.get((prev, a.pos), 0.0))
        chosen.append(best)
        prev = "START" if best.pos == "PUNCT" else best.pos
    return chosen


# ======================== INTEGRATION ============================
class Glosser:
    def __init__(self):
        self.analyzer = Analyzer()

    def gloss_tokens(self, tokens):
        cands = [self.analyzer.analyse(t) if is_word(t)
                 else [Analysis(t, [Morph(t, t, "PUNCT")], "PUNCT", 1.0)] for t in tokens]
        return tag(cands)

    def gloss(self, text):
        return self.gloss_tokens(tokenise(text))


def interlinear(analyses, width=100):
    cols = [(a.token, a.segmented(), a.glossed(), a.pos) for a in analyses]
    w = [max(len(x) for x in c) for c in cols]
    lines, s = [], 0
    while s < len(cols):
        e, tot = s, 0
        while e < len(cols) and (e == s or tot + w[e] + 2 <= width):
            tot += w[e] + 2
            e += 1
        for r in range(4):
            lines.append("  ".join(cols[i][r].ljust(w[i]) for i in range(s, e)).rstrip())
        lines.append("")
        s = e
    return "\n".join(lines).rstrip()


def show(g, text, as_json=False):
    an = g.gloss(text)
    if as_json:
        print(json.dumps([{"token": a.token, "segmentation": a.segmented(), "gloss": a.glossed(),
                           "pos": a.pos} for a in an], ensure_ascii=False, indent=2))
    else:
        print(interlinear(an))
    unk = [a.token for a in an if a.pos == "UNK"]
    if unk:
        print("\n[!] Not analysed (out of vocabulary): " + ", ".join(unk))
    print()


# =========================== EVALUATION ==========================
def evaluate():
    g = Glosser()
    sents = [[l.split("|") for l in blk.strip().splitlines()] for blk in GOLD.strip().split("\n\n")]
    n = seg = gl = ps = cov = 0
    errs = []
    for sent in sents:
        pred = g.gloss_tokens([r[0] for r in sent])
        for (tok, gs, gg, gp), a in zip(sent, pred):
            n += 1
            seg += a.segmented() == gs
            gl += a.glossed() == gg
            ps += a.pos == gp
            cov += a.pos != "UNK"
            if a.glossed() != gg or a.pos != gp:
                errs.append(f"  {tok}: gold {gs} / {gg} / {gp}   pred {a.segmented()} / {a.glossed()} / {a.pos}")
    pct = lambda x: f"{100 * x / n:5.1f}%"
    print(f"Tokens evaluated : {n}\nCoverage         : {pct(cov)}\nSegmentation acc : {pct(seg)}")
    print(f"Gloss accuracy   : {pct(gl)}\nPOS accuracy     : {pct(ps)}")
    if errs:
        print("\nErrors:\n" + "\n".join(errs))


# ============================== MAIN =============================
def main():
    p = argparse.ArgumentParser(description="Interlinear glossing prototype")
    p.add_argument("text", nargs="?", help="sentence to gloss")
    p.add_argument("--file", help="gloss every line of a text file")
    p.add_argument("--json", action="store_true")
    p.add_argument("-i", "--interactive", action="store_true")
    p.add_argument("--eval", action="store_true", help="evaluate on built-in gold data")
    a = p.parse_args()
    g = Glosser()
    if a.eval:
        evaluate()
    elif a.interactive:
        print("Type a sentence (Ctrl+C to quit).")
        while True:
            try:
                line = input("sentence> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line:
                show(g, line, a.json)
    elif a.file:
        for line in open(a.file, encoding="utf-8"):
            if line.strip():
                show(g, line, a.json)
    elif a.text:
        show(g, a.text, a.json)
    else:
        demo = ["Watoto wanasoma vitabu.", "Mpishi alimpenda mtoto.", "Daktari anasoma kitabu."]
        for s in demo:
            show(g, s)


if __name__ == "__main__":
    main()