"""Interest rates and stock markets: United States vs. Jordan.

Run it from the rates-project folder:
    streamlit run app/app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

PROJECT_FOLDER = Path(__file__).parent.parent
TARGET = "up_next_month"

# everything that is different between the two countries
COUNTRIES = {
    "United States": {
        "file": "data/clean/us_monthly.csv",
        "latest_file": "data/clean/us_latest.csv",
        "market": "sp500",
        "market_return": "sp500_return",
        "market_name": "S&P 500",
        "bank": "Fed",
        "rates": ["fed_rate"],
        "rate_change": "fed_change",
        "rate_features": ["fed_change", "fed_change_12m"],
        "other_features": ["sp500_return", "sp500_return_last_month", "inflation", "vix", "oil_return"],
    },
    "Jordan": {
        "file": "data/clean/jordan_monthly.csv",
        "latest_file": "data/clean/jordan_latest.csv",
        "market": "ase",
        "market_return": "ase_return",
        "market_name": "Amman Stock Exchange",
        "bank": "CBJ",
        "rates": ["cbj_rate", "fed_rate"],
        "rate_change": "cbj_change",
        "rate_features": ["cbj_change", "cbj_change_12m", "fed_change", "spread"],
        "other_features": ["ase_return", "ase_return_last_month", "inflation", "vix", "oil_return"],
    },
}


@st.cache_data
def load_data(file):
    return pd.read_csv(PROJECT_FOLDER / file, index_col=0, parse_dates=True)


def train_and_test(data, features, train_share, trees, depth):
    """Train on the first months, test on the last months (never seen in training)."""
    split = int(len(data) * train_share)
    train = data.iloc[:split]
    test = data.iloc[split:]

    model = RandomForestClassifier(n_estimators=trees, max_depth=depth, random_state=42)
    model.fit(train[features], train[TARGET])
    predictions = model.predict(test[features])
    return model, test, predictions


def returns_after(prices, months):
    """The market's % change from each month-end to the month-end `months` later."""
    return prices.shift(-months) / prices - 1


# ---------------------------------------------------------------- sidebar
st.set_page_config(page_title="Rates & Stocks: US vs. Jordan", layout="wide")

st.sidebar.title("Settings")
country = st.sidebar.radio("Country", ["United States", "Jordan"])
use_rates = st.sidebar.checkbox("Include interest-rate features", value=True)
train_share = st.sidebar.slider("Share of months used for training", 0.6, 0.9, 0.8, step=0.05)
trees = st.sidebar.slider("Number of trees", 50, 500, 200, step=50)
depth = st.sidebar.slider("Maximum tree depth", 2, 8, 4)

info = COUNTRIES[country]
data = load_data(info["file"])
features = info["other_features"]
if use_rates:
    features = info["rate_features"] + features

# the forest and its test, used by the "This month" and "Model" tabs
model, test, predictions = train_and_test(data, features, train_share, trees, depth)
forest_accuracy = accuracy_score(test[TARGET], predictions)
always_up = test[TARGET].mean()

# ---------------------------------------------------------------- page
st.title("Do interest rates predict the stock market?")
st.write("A random forest tries to predict whether the market goes **up next month**. "
         "United States (Fed, S&P 500) vs. Jordan (Central Bank of Jordan, Amman Stock Exchange).")

tab_now, tab_data, tab_model, tab_moves, tab_compare = st.tabs(
    ["This month", "Data", "Model", "Rate decisions", "Compare"])

# ---------------------------------------------------------------- This month tab
with tab_now:
    latest = load_data(info["latest_file"])
    month = latest.index[-1]
    next_month = month + pd.offsets.MonthEnd(1)
    row = latest.iloc[-1]
    rate = info["rates"][0]

    st.subheader(f"The latest reading: {month:%B %Y}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"{info['market_name']} that month", f"{row[info['market_return']]:+.1%}")
    col2.metric(f"{info['bank']} rate", f"{row[rate]:.2f}%",
                delta=f"{row[info['rate_change']]:+.2f} that month", delta_color="off")
    if country == "Jordan":
        col3.metric("Spread: CBJ minus Fed", f"{row['spread']:.2f} points")
    else:
        col3.metric("Inflation (yearly)", f"{row['inflation']:.1%}")
    col4.metric("VIX (fear index)", f"{row['vix']:.1f}")

    # a forest trained on ALL the months, to make a call for the coming month
    full_model = RandomForestClassifier(n_estimators=trees, max_depth=depth, random_state=42)
    full_model.fit(data[features], data[TARGET])
    chance_up = full_model.predict_proba(latest[features])[0, 1]
    if chance_up >= 0.5:
        call = "UP"
    else:
        call = "DOWN"

    st.subheader(f"The model's call for {next_month:%B %Y}: {call}")
    st.write(f"Averaged over its {trees} trees, the forest puts the chance of an up month at **{chance_up:.0%}**.")
    st.write(f"**How much to trust it:** on the last {len(test)} months, which it never saw in training, "
             f"the forest was right {forest_accuracy:.1%} of the time, and always guessing 'up' "
             f"was right {always_up:.1%} of the time.")
    if forest_accuracy <= always_up:
        st.warning("So far the model has not beaten simply guessing 'up'. "
                   "Treat this call as a demonstration of the method, not as a forecast to act on.")
    st.caption(f"Trained on all {len(data)} months up to {data.index[-1]:%B %Y}. Not investment advice.")

# ---------------------------------------------------------------- Data tab
with tab_data:
    col1, col2, col3 = st.columns(3)
    col1.metric("Months of data", len(data))
    col2.metric("Months with a rate change", int((data[info["rate_change"]] != 0).sum()))
    col3.metric("Months the market went up", f"{data[TARGET].mean():.0%}")

    st.subheader(info["market_name"])
    st.line_chart(data[info["market"]])

    st.subheader("Interest rates (%)")
    st.line_chart(data[info["rates"]])

    if country == "Jordan":
        st.subheader("Spread: CBJ rate minus Fed rate")
        st.caption("The dinar is pegged to the US dollar, so the CBJ mostly copies the Fed. "
                   "The spread only moves when Jordan does something different.")
        st.line_chart(data["spread"])

    st.subheader("The clean data")
    st.dataframe(data)
    st.download_button("Download as CSV", data.to_csv(), file_name=f"{country}.csv")

# ---------------------------------------------------------------- Model tab
with tab_model:
    st.write(f"Trained on {len(data) - len(test)} months, tested on the last **{len(test)} months** "
             f"({test.index[0]:%b %Y} to {test.index[-1]:%b %Y}), which the model never saw.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Forest accuracy", f"{forest_accuracy:.1%}")
    col2.metric("'Always guess up' accuracy", f"{always_up:.1%}")
    col3.metric("Months the forest predicted 'up'", f"{predictions.mean():.0%}")

    if forest_accuracy > always_up:
        st.success("The forest beats always guessing 'up'.")
    else:
        st.warning("The forest does not beat simply guessing 'up' every month.")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        st.caption("Each test month is counted once: what really happened vs. what the forest guessed.")
        confusion = pd.crosstab(test[TARGET], predictions).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        confusion.index = ["Really down", "Really up"]
        confusion.columns = ["Guessed down", "Guessed up"]
        st.dataframe(confusion)
    with right:
        st.subheader("Feature importance")
        importance = pd.Series(model.feature_importances_, index=features).sort_values()
        st.bar_chart(importance, horizontal=True)

    with st.expander("Every test month: prediction vs. what happened"):
        table = pd.DataFrame({
            "next month's return": test["next_month_return"],
            "actually up": test[TARGET],
            "predicted up": predictions,
        }, index=test.index)
        st.dataframe(table)

# ---------------------------------------------------------------- Rate decisions tab
with tab_moves:
    prices = data[info["market"]]
    rate = info["rates"][0]
    after = pd.DataFrame({
        "1 month": returns_after(prices, 1),
        "3 months": returns_after(prices, 3),
        "6 months": returns_after(prices, 6),
    })
    moves = data[data[info["rate_change"]] != 0]

    def describe_move(date):
        change = moves.loc[date, info["rate_change"]]
        if change > 0:
            kind = "hike"
        else:
            kind = "cut"
        return f"{date:%b %Y}: {kind} of {abs(change):.2f} points, to {moves.loc[date, rate]:.2f}%"

    st.write(f"The {info['bank']} changed its rate in **{len(moves)} months**. "
             f"Pick one to see what the {info['market_name']} did next.")
    options = list(moves.index[::-1])                        # newest decision first
    start = after.loc[options, "6 months"].notna().argmax()  # newest one with 6 months of data
    chosen = st.selectbox("Rate decision", options, index=int(start), format_func=describe_move)

    col1, col2, col3 = st.columns(3)
    for col, period in zip([col1, col2, col3], after.columns):
        value = after.loc[chosen, period]
        typical = after[period].mean()
        if pd.isna(value):
            col.metric(f"Next {period}", "not in the data yet")
        else:
            col.metric(f"Next {period}", f"{value:+.1%}",
                       delta=f"typical: {typical:+.1%}", delta_color="off")

    if country == "Jordan":
        fed_move = moves.loc[chosen, "fed_change"]
        if fed_move == moves.loc[chosen, "cbj_change"]:
            st.info("The Fed made the same move that month: the CBJ was following the Fed.")
        else:
            st.info(f"The Fed's move that month was {fed_move:+.2f}. "
                    "The CBJ did something different, so the spread changed.")

    position = data.index.get_loc(chosen)
    window = prices.iloc[max(position - 3, 0): position + 7]
    st.line_chart(window / prices.iloc[position] * 100)
    st.caption(f"The {info['market_name']} from 3 months before to 6 months after the decision, "
               "set to 100 at the end of the decision month.")

    st.subheader("On average")
    hikes = data[info["rate_change"]] > 0
    cuts = data[info["rate_change"]] < 0
    summary = pd.DataFrame({
        "After a hike": after[hikes].mean(),
        "After a cut": after[cuts].mean(),
        "Any month": after.mean(),
    }).T
    st.dataframe(summary.style.format("{:+.1%}"))
    st.caption(f"Based on {hikes.sum()} hikes and {cuts.sum()} cuts. With so few decisions these averages are rough, "
               "and central banks often cut because markets are already falling, so this shows what followed, not what caused it.")

    with st.expander("All decisions"):
        all_moves = after.loc[moves.index].copy()
        all_moves.insert(0, "change (points)", moves[info["rate_change"]])
        all_moves.insert(1, "new rate (%)", moves[rate])
        st.dataframe(all_moves.iloc[::-1].style.format({
            "change (points)": "{:+.2f}", "new rate (%)": "{:.2f}",
            "1 month": "{:+.1%}", "3 months": "{:+.1%}", "6 months": "{:+.1%}"}, na_rep="not yet"))

# ---------------------------------------------------------------- Compare tab
with tab_compare:
    st.write("Both countries, with and without the interest-rate features (same settings as the sidebar).")
    rows = []
    for name, c in COUNTRIES.items():
        d = load_data(c["file"])
        _, test_c, pred_with = train_and_test(d, c["rate_features"] + c["other_features"],
                                              train_share, trees, depth)
        _, _, pred_without = train_and_test(d, c["other_features"], train_share, trees, depth)
        rows.append({
            "country": name,
            "forest with rates": accuracy_score(test_c[TARGET], pred_with),
            "forest without rates": accuracy_score(test_c[TARGET], pred_without),
            "always guess up": test_c[TARGET].mean(),
        })
    results = pd.DataFrame(rows).set_index("country")

    st.dataframe(results.style.format("{:.1%}"))
    st.bar_chart(results, stack=False)
    st.caption("If the rates mattered, 'forest with rates' would be clearly above both other bars.")
