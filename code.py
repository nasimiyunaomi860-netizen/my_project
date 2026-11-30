"""Task 3 component: POS disambiguation.

The morphological analyser proposes candidate analyses (each carrying a POS).
This tagger chooses one per token using the analyser's score plus a small
tag-bigram bonus table (left-to-right, greedy). Replace BONUS with the
transition estimates from your own Task 3 tagger if you have them.
"""

BONUS = {
    ("START", "NOUN"): 0.2, ("START", "PRON"): 0.2,
    ("NOUN", "VERB"): 0.3, ("VERB", "NOUN"): 0.2,
    ("VERB", "ADV"): 0.2, ("NOUN", "ADV"): 0.1,
}


class RuleTagger:
    def tag(self, candidate_lists):
        prev, chosen = "START", []
        for cands in candidate_lists:
            best = max(cands, key=lambda a: a.score + BONUS.get((prev, a.pos), 0.0))
            chosen.append(best)
            prev = "START" if best.pos == "PUNCT" else best.pos
        return chosen