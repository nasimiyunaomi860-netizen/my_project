"""Evaluate the integrated pipeline against hand-annotated gold data.
Run:  python -m glosser.evaluate [data/gold.tsv]
Gold format: token<TAB>segmentation<TAB>gloss<TAB>POS ; blank line between sentences.
"""
import sys
from pathlib import Path

from .glosser import Glosser, DEFAULT_DATA


def load_gold(path):
    sents, cur = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if cur:
                sents.append(cur)
                cur = []
        else:
            cur.append(line.split("\t"))
    if cur:
        sents.append(cur)
    return sents


def main():
    gold_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA / "gold.tsv"
    g = Glosser()
    n = seg = gl = pos = cov = 0
    errors = []
    for sent in load_gold(gold_path):
        pred = g.gloss_tokens([row[0] for row in sent])
        for row, a in zip(sent, pred):
            tok, gseg, ggloss, gpos = row
            n += 1
            seg += a.segmented() == gseg
            gl += a.glossed() == ggloss
            pos += a.pos == gpos
            cov += a.pos != "UNK"
            if a.glossed() != ggloss or a.pos != gpos:
                errors.append((tok, gseg, a.segmented(), ggloss, a.glossed(), gpos, a.pos))
    pct = lambda x: f"{100 * x / n:5.1f}%"
    print(f"Tokens evaluated : {n}")
    print(f"Coverage         : {pct(cov)}  (tokens with any analysis)")
    print(f"Segmentation acc : {pct(seg)}")
    print(f"Gloss accuracy   : {pct(gl)}")
    print(f"POS accuracy     : {pct(pos)}")
    if errors:
        print("\nErrors:")
        for tok, gs, ps, gg, pg, gp, pp in errors:
            print(f"  {tok}: gold {gs} / {gg} / {gp}   pred {ps} / {pg} / {pp}")


main()