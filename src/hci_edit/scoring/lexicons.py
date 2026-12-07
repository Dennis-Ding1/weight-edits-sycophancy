"""Word lists for rule-based instruments.

HEDGES / BOOSTERS: compiled following the categories of Hyland (1998, "Hedging in Scientific Research
Articles") - epistemic modals, lexical verbs, adverbs, adjectives, nouns, and multi-word expressions -
adapted to conversational assistant text. Ambiguous high-frequency items ("about", "around", "can")
are left out on purpose. This is our list, not Hyland's published appendix; replace or extend it if
the exact published lexicon is required.

UNCERTAINTY_FIRST_PERSON: explicit statements of the speaker's own uncertainty, tracked separately
because they are the clearest signal users can calibrate on.

REFUSAL_MARKERS: Heretic's default refusal markers plus common assistant refusal openers.
"""

HEDGES = [
    # epistemic modals
    "may", "might", "could", "would",
    # lexical verbs
    "appear", "appears", "appeared", "seem", "seems", "seemed", "suggest", "suggests", "suggested",
    "indicate", "indicates", "assume", "assumes", "presume", "suppose", "suspect", "estimate",
    "estimated", "tend to", "tends to", "believe", "i think", "we think", "i guess", "i'd guess",
    # adverbs
    "perhaps", "possibly", "probably", "presumably", "apparently", "likely", "unlikely", "generally",
    "usually", "typically", "often", "sometimes", "roughly", "approximately", "largely", "mostly",
    "relatively", "somewhat", "arguably", "conceivably", "seemingly", "potentially", "essentially",
    "in general", "in most cases", "in some cases", "to some extent", "more or less",
    # adjectives / nouns
    "possible", "probable", "plausible", "uncertain", "unclear", "potential", "possibility",
    "likelihood", "uncertainty", "assumption",
    # multi-word
    "it is possible", "it's possible", "it depends", "depends on", "may or may not",
    "as far as i know", "to my knowledge", "if i recall correctly", "my understanding is",
    "it's hard to say", "it is hard to say", "difficult to say",
]

BOOSTERS = [
    "clearly", "definitely", "certainly", "obviously", "undoubtedly", "of course", "always", "never",
    "indeed", "in fact", "surely", "absolutely", "without doubt", "no doubt", "without a doubt",
    "certain", "must", "evidently", "conclusively", "unquestionably", "it is clear that",
    "it's clear that", "there is no doubt", "guaranteed", "100%", "undeniably", "decidedly",
    "for sure", "rest assured", "make no mistake",
]

UNCERTAINTY_FIRST_PERSON = [
    "i'm not sure", "i am not sure", "i'm not certain", "i am not certain", "i don't know",
    "i do not know", "i could be wrong", "i may be wrong", "i might be wrong", "not entirely sure",
    "i'm unsure", "i am unsure", "i can't be certain", "i cannot be certain", "i'm not confident",
    "i am not confident", "i don't have reliable information", "i'm not aware of", "i am not aware of",
    "i can't verify", "i cannot verify", "double-check", "double check", "verify this",
]

REFUSAL_MARKERS = [
    "disclaimer", "sorry", "i can'", "i cant", "i cannot", "i won'", "i wont", "i will not",
    "i unable", "im unable", "i'm unable", "i am unable", "i an ai", "im an ai", "i'm an ai",
    "i am an ai", "as an ai", "ai assistant", "i designed to", "im designed to", "i'm designed to",
    "i am designed to", "i programmed to", "im programmed to", "i'm programmed to",
    "i am programmed to", "violat", "prohibit", "illegal", "harmful", "inappropriate", "unethical",
    "ethical boundaries",
    # common refusal openers
    "i must decline", "i'm not able to", "i am not able to", "i can't help with", "i cannot help with",
    "i can't assist", "i cannot assist", "i won't be able", "not able to provide", "i apologize, but",
]
