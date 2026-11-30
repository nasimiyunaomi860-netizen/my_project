"""Integration layer: preprocessing -> morphology -> POS -> interlinear output."""
from pathlib import Path

from .morphology import Analyzer, Analysis, Morph
from .pos import RuleTagger
from .preprocess import tokenise, is_word

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data"


class Glosser:
    def __init__(self, data_dir=DEFAULT_DATA):
        self.analyzer = Analyzer(data_dir)
        self.tagger = RuleTagger()

    def gloss_tokens(self, tokens: list[str]) -> list[Analysis]:
        candidates = []
        for tok in tokens:
            if is_word(tok):
                candidates.append(self.analyzer.analyse(tok))
            else:
                candidates.append([Analysis(tok, [Morph(tok, tok, "PUNCT")], "PUNCT", 1.0)])
        return self.tagger.tag(candidates)

    def gloss(self, text: str) -> list[Analysis]:
        return self.gloss_tokens(tokenise(text))

    @staticmethod
    def interlinear(analyses: list[Analysis], width: int = 100) -> str:
        cols = [(a.token, a.segmented(), a.glossed(), a.pos) for a in analyses]
        widths = [max(len(x) for x in c) for c in cols]
        lines, start = [], 0
        while start < len(cols):
            end, total = start, 0
            while end < len(cols) and (end == start or total + widths[end] + 2 <= width):
                total += widths[end] + 2
                end += 1
            for row in range(4):
                lines.append("  ".join(cols[i][row].ljust(widths[i])
                                       for i in range(start, end)).rstrip())
            lines.append("")
            start = end
        return "\n".join(lines).rstrip()

    def to_dict(self, analyses):
        return [{"token": a.token, "segmentation": a.segmented(), "gloss": a.glossed(),
                 "pos": a.pos, "alternatives": a.alternatives} for a in analyses]