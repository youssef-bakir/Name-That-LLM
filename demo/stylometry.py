"""Stylometric feature extraction, copied unchanged from scripts/run_week03_experiment.py
so the demo can run on its own (for example on Hugging Face Spaces)."""
import re
import math
from collections import Counter

import numpy as np
import pandas as pd


FUNCTION_WORDS = [
    "the", "and", "of", "to", "a", "in", "that", "is", "it", "for",
    "as", "with", "on", "was", "by", "this", "are", "from", "or", "an",
    "but", "not", "be", "have", "which", "one", "you", "all", "their", "more",
    "can", "will", "if", "so", "when", "what", "there", "we", "they", "would",
    "about", "like", "into", "than", "other", "could", "its", "also", "even",
    "these", "may", "such", "many", "most", "some", "only", "very", "much",
    "well", "just", "because", "through", "over", "between", "while", "where",
    "how", "each", "both", "however", "therefore", "thus", "moreover", "furthermore"
]

DISCOURSE_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r'\bhowever\b', r'\bfurthermore\b', r'\bmoreover\b', r'\bin summary\b',
        r'\boverall\b', r'\bspecifically\b', r'\bfirstly\b', r'\bsecondly\b',
        r'\bfinally\b', r'\bindeed\b', r'\bnotably\b', r'\btherefore\b',
        r'\bthus\b', r'\bconsequently\b', r'\bin addition\b', r'\bto illustrate\b',
        r'\bfor instance\b', r'\bfor example\b', r'\bin conclusion\b', r'\bin fact\b',
        r'\brather\b', r'\bparticularly\b', r'\bessentially\b', r'\bultimately\b',
        r'\bimportantly\b', r'\badditionally\b', r'\balternatively\b', r'\bmeanwhile\b'
    ]
]

CONTRACTIONS_RGX = re.compile(
    r"\b(can't|won't|don't|doesn't|didn't|it's|i'm|you're|we're|they're|i've|you've|we've|they've|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't|couldn't|shouldn't|wouldn't)\b",
    re.IGNORECASE
)

HYPHEN_COMPOUND_RGX = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")
PAREN_SPAN_RGX = re.compile(r"\([^)]{1,120}\)")
QUOTE_SPAN_RGX = re.compile(r'"[^"]{1,150}"')


def extract_advanced_stylometrics(texts):
    """Extract 140+ stylometric, structural, punctuation, hyphenation, and function-word features."""
    records = []
    opener_texts = []
    punct_seq_texts = []

    for text in texts:
        t_len = len(text)
        if t_len == 0:
            records.append({})
            opener_texts.append("")
            punct_seq_texts.append("")
            continue

        words = re.findall(r"\b[A-Za-z0-9_'-]+\b", text)
        n_words = max(len(words), 1)
        word_lens = [len(w) for w in words] if words else [0]

        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        n_sentences = max(len(sentences), 1)
        sent_word_counts = [len(re.findall(r"\b\w+\b", s)) for s in sentences] if sentences else [0]
        sent_char_counts = [len(s) for s in sentences] if sentences else [0]

        # Sentence openers & closers for dedicated TF-IDF view
        openers = []
        for s in sentences:
            sw = re.findall(r"\b[A-Za-z0-9_'-]+\b", s)
            if len(sw) >= 2:
                openers.append(f"OPEN_{sw[0]}_{sw[1]}")
                openers.append(f"OPEN1_{sw[0]}")
                openers.append(f"CLOSE1_{sw[-1]}")
            elif len(sw) == 1:
                openers.append(f"OPEN1_{sw[0]}")
        opener_texts.append(" ".join(openers))

        # Pure punctuation sequence (captures rhythm like , , — . ; , .)
        puncts_only = re.findall(r"[^\w\s]", text)
        punct_seq_texts.append(" ".join(puncts_only))

        # Punctuation counts
        c_emdash = text.count("—") + text.count("–")
        c_dash = text.count("-")
        c_comma = text.count(",")
        c_semicolon = text.count(";")
        c_colon = text.count(":")
        c_excl = text.count("!")
        c_quest = text.count("?")
        c_quote_dbl = text.count('"') + text.count("“") + text.count("”")
        c_quote_sgl = text.count("'") + text.count("’") + text.count("‘")
        c_paren = text.count("(") + text.count(")")
        c_bracket = text.count("[") + text.count("]")
        c_slash = text.count("/") + text.count("\\")
        c_ellipsis = len(re.findall(r"\.{3,}|…", text))
        c_period = text.count(".")

        # Compound / span structures
        hyphen_compounds = HYPHEN_COMPOUND_RGX.findall(text)
        paren_spans = PAREN_SPAN_RGX.findall(text)
        quote_spans = QUOTE_SPAN_RGX.findall(text)

        # Markdown / formatting
        c_hash = text.count("#")
        c_asterisk = text.count("*")
        c_underscore = text.count("_")
        c_backtick = text.count("`")

        # Casing & character classes
        n_upper = sum(1 for c in text if c.isupper())
        n_lower = sum(1 for c in text if c.islower())
        n_digits = sum(1 for c in text if c.isdigit())
        n_spaces = sum(1 for c in text if c.isspace())
        n_all_caps = sum(1 for w in words if w.isupper() and len(w) > 1)
        n_title = sum(1 for w in words if w.istitle())

        # Lexical diversity
        lower_words = [w.lower() for w in words]
        word_counts = Counter(lower_words)
        n_unique = len(word_counts)
        ttr = n_unique / n_words
        hapax = sum(1 for cnt in word_counts.values() if cnt == 1)
        hapax_ratio = hapax / n_words
        dis_legomena = sum(1 for cnt in word_counts.values() if cnt == 2)
        guiraud = n_unique / math.sqrt(n_words)
        m2 = sum(cnt ** 2 for cnt in word_counts.values())
        yules_k = 10000.0 * (m2 - n_words) / (n_words ** 2) if n_words > 1 else 0.0

        # Discourse & contractions
        n_contractions = len(CONTRACTIONS_RGX.findall(text))
        n_discourse = sum(len(rgx.findall(text)) for rgx in DISCOURSE_PATTERNS)

        # Comma before "and" / "but" (Oxford comma & clause style)
        c_oxford = len(re.findall(r",\s+(and|or|but)\b", text, re.IGNORECASE))
        c_comma_which = len(re.findall(r",\s+(which|where|who)\b", text, re.IGNORECASE))

        feat = {
            "char_count": float(t_len),
            "word_count": float(len(words)),
            "sentence_count": float(n_sentences),
            "mean_sent_len_words": float(np.mean(sent_word_counts)),
            "std_sent_len_words": float(np.std(sent_word_counts)),
            "max_sent_len_words": float(np.max(sent_word_counts)),
            "min_sent_len_words": float(np.min(sent_word_counts)),
            "range_sent_len_words": float(np.max(sent_word_counts) - np.min(sent_word_counts)),
            "mean_sent_len_chars": float(np.mean(sent_char_counts)),
            "std_sent_len_chars": float(np.std(sent_char_counts)),
            "short_sent_ratio": float(sum(1 for c in sent_word_counts if c <= 6) / n_sentences),
            "long_sent_ratio": float(sum(1 for c in sent_word_counts if c >= 25) / n_sentences),
            "mean_word_len": float(np.mean(word_lens)),
            "std_word_len": float(np.std(word_lens)),
            "max_word_len": float(np.max(word_lens)),
            "long_words_ratio": float(sum(1 for wl in word_lens if wl >= 8) / n_words),
            "short_words_ratio": float(sum(1 for wl in word_lens if wl <= 3) / n_words),
            "emdash_per_word": float(c_emdash / n_words),
            "dash_per_word": float(c_dash / n_words),
            "comma_per_word": float(c_comma / n_words),
            "semicolon_per_word": float(c_semicolon / n_words),
            "colon_per_word": float(c_colon / n_words),
            "excl_per_word": float(c_excl / n_words),
            "quest_per_word": float(c_quest / n_words),
            "quote_dbl_per_word": float(c_quote_dbl / n_words),
            "quote_sgl_per_word": float(c_quote_sgl / n_words),
            "parens_per_word": float(c_paren / n_words),
            "brackets_per_word": float(c_bracket / n_words),
            "slash_per_word": float(c_slash / n_words),
            "ellipsis_per_word": float(c_ellipsis / n_words),
            "period_per_word": float(c_period / n_words),
            "oxford_comma_per_word": float(c_oxford / n_words),
            "comma_which_per_word": float(c_comma_which / n_words),
            "hyphen_compounds_per_word": float(len(hyphen_compounds) / n_words),
            "paren_spans_count": float(len(paren_spans)),
            "paren_mean_len": float(np.mean([len(p) for p in paren_spans])) if paren_spans else 0.0,
            "quote_spans_count": float(len(quote_spans)),
            "quote_mean_len": float(np.mean([len(q) for q in quote_spans])) if quote_spans else 0.0,
            "raw_emdash": float(c_emdash),
            "raw_semicolon": float(c_semicolon),
            "raw_colon": float(c_colon),
            "raw_excl": float(c_excl),
            "raw_quest": float(c_quest),
            "hash_count": float(c_hash),
            "asterisk_per_word": float(c_asterisk / n_words),
            "underscore_per_word": float(c_underscore / n_words),
            "backtick_count": float(c_backtick),
            "upper_char_ratio": float(n_upper / t_len),
            "lower_char_ratio": float(n_lower / t_len),
            "digit_char_ratio": float(n_digits / t_len),
            "space_char_ratio": float(n_spaces / t_len),
            "punct_char_ratio": float((t_len - n_upper - n_lower - n_digits - n_spaces) / t_len),
            "all_caps_words_ratio": float(n_all_caps / n_words),
            "title_words_ratio": float(n_title / n_words),
            "type_token_ratio": float(ttr),
            "hapax_ratio": float(hapax_ratio),
            "dis_legomena_ratio": float(dis_legomena / n_words),
            "guiraud_index": float(guiraud),
            "yules_k": float(yules_k),
            "contractions_per_word": float(n_contractions / n_words),
            "discourse_per_word": float(n_discourse / n_words),
        }

        for fw in FUNCTION_WORDS:
            feat[f"fw_{fw}"] = float(word_counts.get(fw, 0) / n_words)

        records.append(feat)

    return pd.DataFrame(records).fillna(0.0), opener_texts, punct_seq_texts


def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)
