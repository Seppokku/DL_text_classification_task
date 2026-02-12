import re
from typing import Iterable, List, Optional, Tuple

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)


def get_stopwords() -> set:
    return set(ENGLISH_STOP_WORDS)


def basic_tokenize(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return [token.lower() for token in _WORD_RE.findall(text)]


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def filter_tokens(tokens: List[str], stopwords: Optional[set] = None) -> List[str]:
    if not stopwords:
        return tokens
    return [token for token in tokens if token not in stopwords]


def stem_tokens(tokens: List[str]) -> List[str]:
    try:
        import importlib

        stem_module = importlib.import_module("nltk.stem")
        stemmer_class = getattr(stem_module, "PorterStemmer")
        stemmer = stemmer_class()
        return [stemmer.stem(token) for token in tokens]
    except Exception:
        return tokens


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    try:
        import importlib

        stem_module = importlib.import_module("nltk.stem")
        lemmatizer_class = getattr(stem_module, "WordNetLemmatizer")
        lemmatizer = lemmatizer_class()
        try:
            return [lemmatizer.lemmatize(token) for token in tokens]
        except LookupError:
            return tokens
    except Exception:
        return tokens


def preprocess_text(
    text: str,
    stopwords: Optional[set] = None,
    use_stem: bool = False,
    use_lemma: bool = False,
) -> str:
    tokens = basic_tokenize(text)
    tokens = filter_tokens(tokens, stopwords=stopwords)
    if use_stem:
        tokens = stem_tokens(tokens)
    if use_lemma:
        tokens = lemmatize_tokens(tokens)
    return " ".join(tokens)


def build_texts(
    texts: Iterable[str],
    stopwords: Optional[set] = None,
    use_stem: bool = False,
    use_lemma: bool = False,
) -> List[str]:
    return [
        preprocess_text(text, stopwords=stopwords, use_stem=use_stem, use_lemma=use_lemma)
        for text in texts
    ]


def load_glove_embeddings(
    glove_path: str,
    word_index: dict,
    embedding_dim: int,
) -> Tuple[List[List[float]], int]:
    embeddings_index = {}
    with open(glove_path, "r", encoding="utf-8") as file:
        for line in file:
            values = line.strip().split()
            if len(values) < embedding_dim + 1:
                continue
            word = values[0]
            coefs = [float(v) for v in values[1:embedding_dim + 1]]
            embeddings_index[word] = coefs

    vocab_size = len(word_index) + 1
    embedding_matrix = [[0.0] * embedding_dim for _ in range(vocab_size)]
    hits = 0
    for word, idx in word_index.items():
        vector = embeddings_index.get(word)
        if vector is not None:
            embedding_matrix[idx] = vector
            hits += 1
    return embedding_matrix, hits
