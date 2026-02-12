import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_hist(series: pd.Series, title: str, bins: int = 50, xlabel: str = ""):
    plt.figure(figsize=(8, 4))
    sns.histplot(series, bins=bins, kde=False)
    plt.title(title)
    if xlabel:
        plt.xlabel(xlabel)
    plt.tight_layout()


def plot_top_tokens(counter, title: str):
    if not counter:
        return
    tokens = list(counter.keys())
    counts = list(counter.values())
    plt.figure(figsize=(8, 4))
    sns.barplot(x=counts, y=tokens, orient="h")
    plt.title(title)
    plt.xlabel("count")
    plt.tight_layout()


def plot_target_distribution(series: pd.Series, title: str):
    plt.figure(figsize=(6, 4))
    sns.countplot(y=series, order=series.value_counts().index)
    plt.title(title)
    plt.xlabel("count")
    plt.ylabel(series.name or "target")
    plt.tight_layout()
