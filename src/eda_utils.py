import pandas as pd

try:
    from src.text_utils import word_count
except Exception:
    from .text_utils import word_count


def add_text_stats(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    result = df.copy()
    result["word_count"] = result[text_col].apply(word_count)
    result["char_count"] = result[text_col].astype(str).str.len()
    return result


def summarize_missing(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["missing_count", "missing_pct"])
    summary = df.isna().sum().to_frame("missing_count")
    summary["missing_pct"] = summary["missing_count"] / len(df) * 100
    return summary.sort_values("missing_count", ascending=False)
