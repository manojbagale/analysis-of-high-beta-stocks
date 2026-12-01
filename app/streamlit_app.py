"""Simple local classroom demonstration of the machine learning pipeline."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="High-Beta Stock Analysis", layout="wide")
st.title("High-Beta Stock Analysis")
st.write("Can we identify stocks likely to have an unusually large price movement on the next trading day?")


def read_csv(name):
    path = ROOT / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


prices = read_csv("data/raw/prices.csv")
panel = read_csv("data/processed/market_panel.csv")
results = read_csv("reports/fold_metrics.csv")
news = read_csv("data/processed/scored_news.csv")

st.header("1. Dataset")
if prices.empty:
    st.info("Download the market data first.")
else:
    st.write(f"{len(prices):,} daily observations across {prices.ticker.nunique()} stocks and market indicators.")
    symbols = sorted(panel.ticker.unique()) if not panel.empty else sorted(prices.ticker.unique())
    ticker = st.selectbox("Choose a stock", symbols)
    stock = prices[prices.ticker.eq(ticker)].sort_values("date")
    st.line_chart(stock.set_index("date")["close"])
    st.dataframe(stock.tail(10), hide_index=True)

st.header("2. Features (X) and target (y)")
st.write("We calculate features from past and current market prices. The target is 1 for an extreme next-day movement and 0 otherwise.")
st.write("An extreme movement exceeds the stock's 90th percentile of absolute returns in the training set.")
if not panel.empty:
    columns = ["date", "ret_1d", "momentum_20d", "volatility_20d", "volume_ratio_20d"]
    st.dataframe(panel[panel.ticker.eq(ticker)].sort_values("date")[columns].tail(10),
                 hide_index=True)
    st.caption("Returns and volatility are fractions: 0.05 means 5%.")
st.write("We train on earlier dates and test on later dates to avoid using future information.")

st.header("3. Model comparison")
if results.empty:
    st.info("Run high-beta evaluate --prices data/raw/prices.csv")
else:
    selected = results[results.ablation.eq("market-only")]
    classifiers = selected[selected.model.ne("linear_regression_abs_return")]
    if not classifiers.empty:
        names = {"dummy": "Dummy baseline", "decision_tree": "Decision Tree",
                 "logistic_regression": "Logistic Regression", "random_forest": "Random Forest",
                 "svm_rbf": "SVM", "mlp": "Neural Network"}
        scores = classifiers.groupby("model")[["pr_auc", "precision", "recall", "f1"]].mean()
        scores = scores.rename(index=names, columns={"pr_auc": "Average precision",
                                "precision": "Precision", "recall": "Recall", "f1": "F1"})
        scores = scores.sort_values("Average precision", ascending=False)
        st.bar_chart(scores["Average precision"])
        st.dataframe(scores.round(4))
        st.caption(f"Mean across {classifiers.fold.nunique()} test folds. Higher average precision is better. "
                   "It measures ranking quality, not the percentage of correct predictions.")
    regression = selected[selected.model.eq("linear_regression_abs_return")]
    if not regression.empty:
        st.write(f"Linear regression (separate continuous target): mean absolute error = "
                 f"{regression.mae_abs_return.mean():.2%}.")

st.header("4. Financial news sentiment")
st.write("FinBERT converts a headline into positive, negative and neutral scores.")
if news.empty:
    st.info("Run FinBERT on recent headlines first.")
else:
    st.write(f"{len(news)} headlines scored.")
    articles = news.reset_index(drop=True)
    i = st.selectbox("Choose a headline", articles.index.tolist(),
                     format_func=lambda i: f"{articles.loc[i, 'ticker']} — {articles.loc[i, 'headline']}")
    row = articles.loc[i]
    probabilities = pd.Series({"Positive": row.p_positive, "Negative": row.p_negative,
                               "Neutral": row.p_neutral})
    st.bar_chart(probabilities)
    st.write(f"Sentiment: {probabilities.idxmax()}. Score: {row.p_positive - row.p_negative:+.3f}.")
st.caption("News sentiment is demonstrated separately. We have not established that adding news improves prediction accuracy. Research demo only.")
