"""Task 2 component: rule-based morphological analyser (finite-state template).

Verbs are parsed with a left-to-right template, i.e. a small finite-state
network:   SUBJ -> TENSE -> [OBJ] -> ROOT -> FINAL-VOWEL
Nouns are parsed as  CLASS-PREFIX -> STEM.
All affix tables live in data/affixes.json so the group can swap in the
language and affix inventory from its own Task 2 work.
"""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Morph:
    form: str
    gloss: str
    kind: str  # SUBJ, TENSE, OBJ, ROOT, FV, PREFIX, STEM, FUNC, PUNCT, UNK


@dataclass
class Analysis:
    token: str
    morphs: list
    pos: str
    score: float
    alternatives: int = 0  # how many competing analyses existed

    def segmented(self) -> str:
        return "-".join(m.form for m in self.morphs)

    def glossed(self) -> str:
        return "-".join(m.gloss for m in self.morphs)


class Analyzer:
    def __init__(self, data_dir):
        d = json.loads(Path(data_dir, "affixes.json").read_text(encoding="utf-8"))
        self.subj = d["subject"]
        self.tense = d["tense"]
        self.obj = d["object"]
        self.verb_roots = d["verb_roots"]
        self.final_vowels = d["final_vowels"]
        self.noun_prefixes = d["noun_prefixes"]
        self.noun_stems = d["noun_stems"]
        self.function_words = d["function_words"]  # form -> [gloss, POS]

    # ------------------------------------------------------------------
    def analyse(self, token: str) -> list[Analysis]:
        t = token.lower()
        results = []
        if t in self.function_words:
            gloss, pos = self.function_words[t]
            results.append(Analysis(token, [Morph(t, gloss, "FUNC")], pos, 3.0))
        results += self._verb(token, t)
        results += self._noun(token, t)
        if not results:  # out-of-vocabulary: keep the token, flag it
            results.append(Analysis(token, [Morph(t, "?", "UNK")], "UNK", 0.0))
        results.sort(key=lambda a: -a.score)
        for a in results:
            a.alternatives = len(results) - 1
        return results

    # ------------------------------------------------------------------
    def _verb(self, token, t):
        out = []
        for sf, sg in self.subj.items():
            if not t.startswith(sf):
                continue
            r1 = t[len(sf):]
            for tf, tg in self.tense.items():
                if not r1.startswith(tf):
                    continue
                r2 = r1[len(tf):]
                for of, og in [("", None)] + list(self.obj.items()):
                    if not r2.startswith(of):
                        continue
                    r3 = r2[len(of):]
                    for root, rg in self.verb_roots.items():
                        if not r3.startswith(root):
                            continue
                        fv = r3[len(root):]
                        if fv not in self.final_vowels:
                            continue
                        morphs = [Morph(sf, sg + ".SUBJ", "SUBJ"), Morph(tf, tg, "TENSE")]
                        if og:
                            morphs.append(Morph(of, og, "OBJ"))
                        morphs += [Morph(root, rg, "ROOT"),
                                   Morph(fv, self.final_vowels[fv], "FV")]
                        score = 2.0 - (0.1 if og else 0.0)  # prefer simpler parses
                        out.append(Analysis(token, morphs, "VERB", score))
        return out

    def _noun(self, token, t):
        out = []
        for pf, pg in self.noun_prefixes.items():
            if t.startswith(pf):
                stem = t[len(pf):]
                if stem in self.noun_stems:
                    out.append(Analysis(
                        token,
                        [Morph(pf, pg, "PREFIX"), Morph(stem, self.noun_stems[stem], "STEM")],
                        "NOUN", 2.0))
        return out