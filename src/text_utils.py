import re
from collections import Counter
from typing import Iterable, List, Optional, Tuple

from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

_WORD_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)


def tokenize(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return [token.lower() for token in _WORD_RE.findall(text)]


def word_count(text: str) -> int:
    return len(tokenize(text))


def get_top_tokens(
    texts: Iterable[str],
    n: int = 20,
    min_token_len: int = 2,
    stopwords: Optional[set] = None,
) -> Counter:
    counter: Counter = Counter()
    for text in texts:
        tokens = [token for token in tokenize(text) if len(token) >= min_token_len]
        if stopwords:
            tokens = [token for token in tokens if token not in stopwords]
        counter.update(tokens)
    return Counter(dict(counter.most_common(n)))


def get_stopwords() -> set:
    return set(ENGLISH_STOP_WORDS)


def get_stopword_counts(texts: Iterable[str], n: int = 20) -> Counter:
    stopwords = get_stopwords()
    counter: Counter = Counter()
    for text in texts:
        tokens = [token for token in tokenize(text) if token in stopwords]
        counter.update(tokens)
    return Counter(dict(counter.most_common(n)))


def get_top_ngrams(
    texts: Iterable[str],
    ngram_range: Tuple[int, int] = (2, 2),
    top_n: int = 20,
    min_df: int = 2,
    stop_words: Optional[set] = None,
) -> Counter:
    vectorizer = CountVectorizer(
        ngram_range=ngram_range,
        stop_words=stop_words,
        min_df=min_df,
        token_pattern=r"(?u)\b\w\w+\b",
    )
    matrix = vectorizer.fit_transform(texts)
    counts = matrix.sum(axis=0).A1
    vocab = vectorizer.get_feature_names_out()
    top_idx = counts.argsort()[::-1][:top_n]
    top_pairs = {vocab[i]: int(counts[i]) for i in top_idx}
    return Counter(top_pairs)


def get_top_lemmas(
    texts: Iterable[str],
    n: int = 20,
    min_token_len: int = 2,
    stopwords: Optional[set] = None,
) -> Counter:
    """
    Лемматизация по возможности через NLTK. Если NLTK/WordNet недоступны,
    возвращаем топ токенов без лемматизации.
    """
    try:
        import importlib

        nltk_module = importlib.import_module("nltk")
        stem_module = importlib.import_module("nltk.stem")
        lemmatizer_class = getattr(stem_module, "WordNetLemmatizer")
        lemmatizer = lemmatizer_class()

        def lemmatize_tokens(tokens: List[str]) -> List[str]:
            try:
                return [lemmatizer.lemmatize(token) for token in tokens]
            except LookupError:
                return tokens

    except Exception:
        def lemmatize_tokens(tokens: List[str]) -> List[str]:
            return tokens

    counter: Counter = Counter()
    for text in texts:
        tokens = [token for token in tokenize(text) if len(token) >= min_token_len]
        if stopwords:
            tokens = [token for token in tokens if token not in stopwords]
        tokens = lemmatize_tokens(tokens)
        counter.update(tokens)
    return Counter(dict(counter.most_common(n)))
