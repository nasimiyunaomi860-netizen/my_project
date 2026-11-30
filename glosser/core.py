from pathlib import Path

from morphology import Analyzer
from .preprocess import tokenise


class Glosser:

    def __init__(self):
        data_dir = Path(__file__).resolve().parent.parent / "data"
        self.analyzer = Analyzer(data_dir)

    def gloss(self, text):
        tokens = tokenise(text)

        results = []

        for token in tokens:
            if token in ".!?,":
                from morphology import Morph, Analysis

                results.append(
                    Analysis(token, [Morph(token, token, "PUNCT")],
                             "PUNCT", 1.0)
                )
            else:
                results.extend(self.analyzer.analyse(token))

        return results

    def interlinear(self, analyses):
        words = [a.token for a in analyses]
        segmented = [a.segmented() for a in analyses]
        glossed = [a.glossed() for a in analyses]
        pos = [a.pos for a in analyses]

        return "\n".join([
            " ".join(words),
            " ".join(segmented),
            " ".join(glossed),
            " ".join(pos)
        ])

    def to_dict(self, analyses):
        return [
            {
                "token": a.token,
                "segmented": a.segmented(),
                "glossed": a.glossed(),
                "pos": a.pos,
                "score": a.score
            }
            for a in analyses
        ]
