import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import balanced_accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import FeatureUnion
import lightgbm as lgb
import os
import json

def extract_stylometric_features(texts):
    """
    Extract ~50 rich stylometric, punctuation, structural, and lexical features
    from raw texts preserving original casing and formatting.
    """
    records = []
    
    # Transition words & discourse markers
    discourse_markers = [
        r'\bhowever\b', r'\bfurthermore\b', r'\bmoreover\b', r'\bin summary\b',
        r'\boverall\b', r'\bspecifically\b', r'\bfirstly\b', r'\bsecondly\b',
        r'\bfinally\b', r'\bindeed\b', r'\bnotably\b', r'\btherefore\b',
        r'\bthus\b', r'\bconsequently\b', r'\bin addition\b', r'\bto illustrate\b',
        r'\bfor instance\b', r'\bfor example\b', r'\bin conclusion\b'
    ]
    discourse_regexes = [re.compile(p, re.IGNORECASE) for p in discourse_markers]
    
    # Contractions
    contractions_pattern = re.compile(r"\b(can't|won't|don't|doesn't|didn't|it's|i'm|you're|we're|they're|i've|you've|we've|they've|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't)\b", re.IGNORECASE)

    for text in texts:
        t_len = len(text)
        if t_len == 0:
            records.append({f"feat_{i}": 0.0 for i in range(60)})
            continue
            
        words = re.findall(r'\b\w+\b', text)
        n_words = len(words)
        word_lens = [len(w) for w in words] if n_words > 0 else [0]
        
        # Sentences
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        n_sentences = max(len(sentences), 1)
        sent_word_counts = [len(re.findall(r'\b\w+\b', s)) for s in sentences] if sentences else [0]
        
        # Paragraphs & lines
        lines = text.splitlines()
        n_lines = len(lines)
        empty_lines = sum(1 for line in lines if not line.strip())
        
        # Punctuation counts
        c_emdash = text.count('—') + text.count('–')
        c_dash = text.count('-')
        c_comma = text.count(',')
        c_semicolon = text.count(';')
        c_colon = text.count(':')
        c_excl = text.count('!')
        c_quest = text.count('?')
        c_quote_dbl = text.count('"')
        c_quote_sgl = text.count("'")
        c_paren_open = text.count('(')
        c_paren_close = text.count(')')
        c_bracket = text.count('[') + text.count(']')
        c_brace = text.count('{') + text.count('}')
        c_slash = text.count('/') + text.count('\\')
        c_ellipsis = len(re.findall(r'\.{3,}|…', text))
        
        # Markdown & structure features
        c_hash = text.count('#')
        c_asterisk = text.count('*')
        c_underscore = text.count('_')
        c_backtick = text.count('`')
        c_triple_backtick = text.count('```')
        c_gt = text.count('>')
        c_bullet_lines = sum(1 for line in lines if re.match(r'^\s*[-*+]\s+', line))
        c_numbered_lines = sum(1 for line in lines if re.match(r'^\s*\d+\.\s+', line))
        
        # Casing & digits
        n_upper = sum(1 for c in text if c.isupper())
        n_lower = sum(1 for c in text if c.islower())
        n_digits = sum(1 for c in text if c.isdigit())
        n_spaces = sum(1 for c in text if c.isspace())
        n_all_caps_words = sum(1 for w in words if w.isupper() and len(w) > 1)
        n_title_words = sum(1 for w in words if w.istitle())
        
        # Lexical diversity
        word_counts = Counter(w.lower() for w in words)
        n_unique_words = len(word_counts)
        ttr = n_unique_words / n_words if n_words > 0 else 0.0
        hapax = sum(1 for w, cnt in word_counts.items() if cnt == 1)
        hapax_ratio = hapax / n_words if n_words > 0 else 0.0
        
        # Contractions and discourse
        n_contractions = len(contractions_pattern.findall(text))
        n_discourse = sum(len(rgx.findall(text)) for rgx in discourse_regexes)
        
        feat = {
            # Length metrics
            "char_count": float(t_len),
            "word_count": float(n_words),
            "sentence_count": float(n_sentences),
            "line_count": float(n_lines),
            "empty_line_count": float(empty_lines),
            
            # Sentence level stats
            "mean_sent_len_words": float(np.mean(sent_word_counts)),
            "std_sent_len_words": float(np.std(sent_word_counts)),
            "max_sent_len_words": float(np.max(sent_word_counts)),
            "mean_sent_len_chars": float(t_len / n_sentences),
            "short_sentences_ratio": float(sum(1 for cnt in sent_word_counts if cnt <= 5) / n_sentences),
            "long_sentences_ratio": float(sum(1 for cnt in sent_word_counts if cnt >= 25) / n_sentences),
            
            # Word level stats
            "mean_word_len": float(np.mean(word_lens)),
            "std_word_len": float(np.std(word_lens)),
            "max_word_len": float(np.max(word_lens)),
            "words_per_line": float(n_words / max(n_lines, 1)),
            
            # Punctuation frequencies normalized by word count
            "emdash_per_word": float(c_emdash / max(n_words, 1)),
            "dash_per_word": float(c_dash / max(n_words, 1)),
            "comma_per_word": float(c_comma / max(n_words, 1)),
            "semicolon_per_word": float(c_semicolon / max(n_words, 1)),
            "colon_per_word": float(c_colon / max(n_words, 1)),
            "excl_per_word": float(c_excl / max(n_words, 1)),
            "quest_per_word": float(c_quest / max(n_words, 1)),
            "quote_dbl_per_word": float(c_quote_dbl / max(n_words, 1)),
            "quote_sgl_per_word": float(c_quote_sgl / max(n_words, 1)),
            "parens_per_word": float((c_paren_open + c_paren_close) / max(n_words, 1)),
            "brackets_per_word": float(c_bracket / max(n_words, 1)),
            "braces_per_word": float(c_brace / max(n_words, 1)),
            "slash_per_word": float(c_slash / max(n_words, 1)),
            "ellipsis_per_word": float(c_ellipsis / max(n_words, 1)),
            
            # Raw punctuation counts
            "raw_emdash": float(c_emdash),
            "raw_semicolon": float(c_semicolon),
            "raw_colon": float(c_colon),
            "raw_excl": float(c_excl),
            "raw_quest": float(c_quest),
            
            # Markdown and layout
            "hash_count": float(c_hash),
            "asterisk_per_word": float(c_asterisk / max(n_words, 1)),
            "underscore_per_word": float(c_underscore / max(n_words, 1)),
            "backtick_count": float(c_backtick),
            "codeblock_count": float(c_triple_backtick),
            "gt_count": float(c_gt),
            "bullet_lines_ratio": float(c_bullet_lines / max(n_lines, 1)),
            "numbered_lines_ratio": float(c_numbered_lines / max(n_lines, 1)),
            "has_markdown_header": float(c_hash > 0),
            "has_bullet_list": float(c_bullet_lines > 0),
            "has_numbered_list": float(c_numbered_lines > 0),
            "has_codeblock": float(c_triple_backtick > 0),
            
            # Casing & ratios
            "upper_char_ratio": float(n_upper / t_len),
            "digit_char_ratio": float(n_digits / t_len),
            "space_char_ratio": float(n_spaces / t_len),
            "all_caps_words_ratio": float(n_all_caps_words / max(n_words, 1)),
            "title_words_ratio": float(n_title_words / max(n_words, 1)),
            
            # Lexical diversity
            "type_token_ratio": float(ttr),
            "hapax_ratio": float(hapax_ratio),
            
            # Discourse and contractions
            "contractions_per_word": float(n_contractions / max(n_words, 1)),
            "discourse_per_word": float(n_discourse / max(n_words, 1)),
        }
        records.append(feat)
        
    return pd.DataFrame(records)

if __name__ == "__main__":
    train_df = pd.read_csv("data/train.csv")
    folds_df = pd.read_csv("artifacts/week_00/folds_seed42.csv")
    df = train_df.merge(folds_df[['id', 'fold']], on='id', how='left')
    
    print(f"Loaded merged data: {df.shape}")
    print(f"Extracting stylometric features...")
    sty_df = extract_stylometric_features(df['text'])
    print(f"Extracted {sty_df.shape[1]} stylometric features.")
    print("Features summary:")
    print(sty_df.describe().T[['mean', 'std', 'min', 'max']].head(10))
