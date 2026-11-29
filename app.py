"""Chapter 13 Pandas Quiz Explorer — Python for Data Analysis (3rd ed.)

인공지능모델운영 · 2026 Fall · CANLAS NICOLE (2555039)
Run locally:  streamlit run app.py
"""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets"
COBALT, GREY = "#3454D1", "#A7AFBE"

st.set_page_config(page_title="Chapter 13 Pandas Quiz Explorer", page_icon="🐼", layout="wide")


# ---------------------------------------------------------------- data loaders
@st.cache_data(show_spinner="Loading Bitly click log…")
def load_bitly():
    return pd.read_json(f"{BASE}/bitly_usagov/example.txt", lines=True)[["a", "tz"]]


@st.cache_data(show_spinner="Loading MovieLens 1M (about 15 seconds the first time)…")
def load_movielens():
    def read(file, cols):
        return pd.read_table(f"{BASE}/movielens/{file}", sep="::", header=None,
                             names=cols, engine="python")
    users = read("users.dat", ["user_id", "gender", "age", "occupation", "zip"])
    ratings = read("ratings.dat", ["user_id", "movie_id", "rating", "timestamp"])
    movies = read("movies.dat", ["movie_id", "title", "genres"])
    return pd.merge(pd.merge(ratings, users), movies), movies


@st.cache_data(show_spinner="Downloading 131 yearly baby-name files…")
def load_babynames():
    url = f"{BASE}/babynames/yob{{}}.txt"

    def load_year(year):
        return pd.read_csv(url.format(year), names=["name", "sex", "births"]).assign(year=year)

    with ThreadPoolExecutor(max_workers=16) as ex:
        names = pd.concat(ex.map(load_year, range(1880, 2011)), ignore_index=True)
    names["decade"] = names["year"] // 10 * 10
    return names


@st.cache_data(show_spinner="Loading USDA food database…")
def load_usda():
    with urllib.request.urlopen(f"{BASE}/usda_food/database.json") as resp:
        db = json.load(resp)
    info = (pd.DataFrame(db, columns=["description", "group", "id", "manufacturer"])
              .rename(columns={"description": "food", "group": "fgroup"}))
    nutrients = (pd.concat([pd.DataFrame(r["nutrients"]).assign(id=r["id"]) for r in db],
                           ignore_index=True)
                   .drop_duplicates()
                   .rename(columns={"description": "nutrient", "group": "nutgroup"}))
    return pd.merge(nutrients, info, on="id")


@st.cache_data(show_spinner="Loading FEC contributions (Parquet)…")
def load_fec():
    cols = ["cand_nm", "contbr_st", "contbr_occupation", "contb_receipt_amt"]
    fec = pd.read_parquet(f"{BASE}/fec/fec.parquet", columns=cols)
    mrbo = fec[(fec["contb_receipt_amt"] > 0) &
               fec["cand_nm"].isin(["Obama, Barack", "Romney, Mitt"])].copy()
    occ_mapping = {
        "INFORMATION REQUESTED PER BEST EFFORTS": "NOT PROVIDED",
        "INFORMATION REQUESTED": "NOT PROVIDED",
        "INFORMATION REQUESTED (BEST EFFORTS)": "NOT PROVIDED",
        "C.E.O.": "CEO",
    }
    mrbo["contbr_occupation"] = mrbo["contbr_occupation"].replace(occ_mapping)
    return mrbo


# ---------------------------------------------------------------- helpers
def quiz_note(is_default: bool):
    if is_default:
        st.success("These settings match the quiz conditions, so this is the graded answer.", icon="✅")
    else:
        st.info("You changed a setting, so this view no longer matches the quiz conditions. "
                "Use **Reset to quiz settings** to return to the graded answer.", icon="🧪")


def init_state(key_defaults: dict):
    for k, v in key_defaults.items():
        st.session_state.setdefault(k, v)


def reset_button(key_defaults: dict):
    def _reset():
        for k, v in key_defaults.items():
            st.session_state[k] = v
    st.button("Reset to quiz settings", on_click=_reset)


def download(df: pd.DataFrame, name: str):
    st.download_button("Download answer as CSV", df.to_csv(index=True).encode("utf-8-sig"),
                       file_name=name, mime="text/csv")


# ---------------------------------------------------------------- pages
def overview():
    st.title("Chapter 13 Pandas Quiz Explorer")
    st.write("Five quizzes from *Python for Data Analysis* (3rd ed.), Chapter 13, solved with pandas and "
             "rebuilt as an interactive app. Each page opens with the graded answer under the exact quiz "
             "conditions. The controls below each answer let you test how sensitive the result is to those "
             "conditions.")
    st.dataframe(pd.DataFrame({
        "Quiz": ["1 · Bitly 1.USA.gov", "2 · MovieLens 1M", "3 · US Baby Names", "4 · USDA Food", "5 · 2012 FEC"],
        "Question": ["Which top time zones have the highest share of Windows users?",
                     "Which movie splits men and women most in each genre?",
                     "Which names switched from boys' to girls' names (1900s → 2000s)?",
                     "Which foods have at least twice their food group's median protein?",
                     "Which states gave Obama the largest share of donations?"],
        "Core pandas techniques": ["dropna, np.where, groupby + transform, unstack/stack",
                                   "merge, pivot_table, explode, groupby + idxmax",
                                   "pivot_table, unstack, boolean filtering",
                                   "json normalization, transform('median'), named agg",
                                   "Parquet, replace, pivot_table, div, join"],
    }), hide_index=True, width="stretch")
    st.caption("Data: github.com/wesm/pydata-book (3rd-edition branch). Datasets load on first visit to each "
               "page and are cached afterwards. "
               "CANLAS NICOLE · 2555039 · 빅데이터 · 인공지능모델운영 (2026 Fall)")


def quiz1():
    st.title("Quiz 1 · Bitly 1.USA.gov")
    st.write("Share of Windows users among the most active time zones.")
    defaults = {"q1_topn": 10, "q1_show": 5}
    init_state(defaults)
    c1, c2, c3 = st.columns([1, 1, 1])
    topn = c1.slider("Time zones to compare (by total clicks)", 5, 20, key="q1_topn")
    show = c2.slider("Rows in the answer", 3, 10, key="q1_show")
    with c3:
        st.write("")
        reset_button(defaults)

    frame = load_bitly()
    df = frame.dropna(subset=["a"]).copy()
    df["tz"] = df["tz"].fillna("Missing").replace("", "Unknown")
    df["os"] = np.where(df["a"].str.contains("Windows"), "Windows", "Not Windows")

    top = df["tz"].value_counts().nlargest(topn).index
    result = (df[df["tz"].isin(top)].groupby(["tz", "os"]).size()
              .unstack(fill_value=0).stack().reset_index(name="count"))
    result["ratio"] = result["count"] / result.groupby("tz")["count"].transform("sum")
    answer = (result[result["os"] == "Windows"].sort_values("ratio", ascending=False)
              .head(show).reset_index(drop=True))

    quiz_note(topn == defaults["q1_topn"] and show == defaults["q1_show"])
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Answer")
        st.dataframe(answer, hide_index=True, width="stretch",
                     column_config={"ratio": st.column_config.ProgressColumn("ratio", format="%.3f",
                                                                             min_value=0, max_value=1)})
        download(answer, "quiz1_answer.csv")
    with right:
        order = (result[result["os"] == "Windows"].sort_values("ratio")["tz"]).tolist()
        fig = px.bar(result, x="ratio", y="tz", color="os", orientation="h",
                     category_orders={"tz": order[::-1], "os": ["Windows", "Not Windows"]},
                     color_discrete_map={"Windows": COBALT, "Not Windows": GREY},
                     hover_data=["count"], title=f"Operating system share, top {topn} time zones")
        fig.update_layout(xaxis_tickformat=".0%", legend_title=None, yaxis_title=None, height=420)
        st.plotly_chart(fig, width="stretch")
    with st.expander("Full long-format table (tz, os, count, ratio)"):
        st.dataframe(result, hide_index=True, width="stretch")


def quiz2():
    st.title("Quiz 2 · MovieLens 1M")
    st.write("For each genre, the movie where men's and women's average ratings differ the most "
             "(diff = M − F; negative means women rated it higher).")
    defaults = {"q2_min": 250}
    init_state(defaults)
    c1, c2 = st.columns([2, 1])
    min_ratings = c1.slider("Minimum number of ratings per movie", 50, 1000, step=50, key="q2_min")
    with c2:
        st.write("")
        reset_button(defaults)

    data, movies = load_movielens()
    counts = data.groupby("title").size()
    active = counts.index[counts >= min_ratings]
    mean_ratings = data.pivot_table("rating", index="title", columns="gender", aggfunc="mean").loc[active]
    mean_ratings["diff"] = mean_ratings["M"] - mean_ratings["F"]

    genres = movies.assign(genre=movies["genres"].str.split("|")).explode("genre")[["title", "genre"]]
    merged = genres.merge(mean_ratings["diff"].reset_index(), on="title")
    idx = merged["diff"].abs().groupby(merged["genre"]).idxmax()
    answer = merged.loc[idx, ["genre", "title", "diff"]].sort_values("diff").reset_index(drop=True)

    quiz_note(min_ratings == defaults["q2_min"])
    st.caption(f"{len(active):,} movies meet the threshold.")
    left, right = st.columns([3, 2])
    with left:
        fig = px.bar(answer, x="diff", y="genre", orientation="h", hover_data=["title"],
                     color=np.where(answer["diff"] < 0, "Women rated higher", "Men rated higher"),
                     color_discrete_map={"Women rated higher": "#C2417A", "Men rated higher": COBALT},
                     title="Largest gender gap per genre")
        fig.update_layout(yaxis={"categoryorder": "array", "categoryarray": answer["genre"].tolist()},
                          legend_title=None, yaxis_title=None, height=560)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Answer")
        st.dataframe(answer.round({"diff": 4}), hide_index=True, width="stretch", height=560)
        download(answer, "quiz2_answer.csv")

    with st.expander("Look up any movie's gender gap"):
        title = st.selectbox("Movie", mean_ratings.sort_values("diff").index)
        st.dataframe(mean_ratings.loc[[title]].round(3), width="stretch")


def quiz3():
    st.title("Quiz 3 · US Baby Names 1880–2010")
    st.write("Names whose share of girls (F / (M + F)) crossed from one side to the other between two decades.")
    defaults = {"q3_from": 1900, "q3_to": 2000, "q3_min": 500, "q3_range": (0.2, 0.8)}
    init_state(defaults)
    decades = list(range(1880, 2011, 10))
    c1, c2, c3, c4 = st.columns(4)
    d_from = c1.selectbox("From decade", decades, key="q3_from")
    d_to = c2.selectbox("To decade", decades, key="q3_to")
    min_births = c3.number_input("Minimum births in both decades", 0, 10000, step=100, key="q3_min")
    lo, hi = c4.slider("Girls' share: below → above", 0.0, 1.0, step=0.05, key="q3_range")
    reset_button(defaults)
    if d_from >= d_to:
        st.warning("Choose a From decade earlier than the To decade.")
        return

    names = load_babynames()
    by_sex = names.pivot_table("births", index=["name", "decade"], columns="sex", aggfunc="sum", fill_value=0)
    total = by_sex.sum(axis=1).unstack("decade", fill_value=0)
    keep = total.index[(total[d_from] >= min_births) & (total[d_to] >= min_births)]
    female_ratio = (by_sex["F"] / (by_sex["F"] + by_sex["M"])).unstack("decade").loc[keep]
    flipped = female_ratio[(female_ratio[d_from] < lo) & (female_ratio[d_to] > hi)]
    answer = flipped[[d_from, d_to]].round(3).sort_values(d_to, ascending=False)

    is_default = (d_from, d_to, min_births, (lo, hi)) == (1900, 2000, 500, (0.2, 0.8))
    quiz_note(is_default)
    if is_default:
        st.caption("Try lowering the minimum-births threshold: Ashley, Madison and Shelby also flipped, "
                   "but had fewer than 500 births in the 1900s.")
    left, right = st.columns([1, 2])
    with left:
        st.subheader(f"Answer: {len(answer)} name{'s' if len(answer) != 1 else ''}")
        st.dataframe(answer, width="stretch")
        download(answer, "quiz3_answer.csv")
    with right:
        if answer.empty:
            st.info("No names meet these conditions. Loosen the thresholds to see candidates.")
        else:
            shown = answer.index[:12]
            long = female_ratio.loc[shown].T.reset_index().melt(id_vars="decade", var_name="name",
                                                                value_name="girls_share")
            fig = px.line(long, x="decade", y="girls_share", color="name", markers=True,
                          title="Share of girls by decade" + (" (first 12 names)" if len(answer) > 12 else ""))
            fig.add_hrect(y0=0, y1=lo, fillcolor=GREY, opacity=0.12, line_width=0)
            fig.add_hrect(y0=hi, y1=1, fillcolor=COBALT, opacity=0.08, line_width=0)
            fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1.02], legend_title=None, height=460)
            st.plotly_chart(fig, width="stretch")


def quiz4():
    st.title("Quiz 4 · USDA Food Database")
    ndata = load_usda()
    defaults = {"q4_nutrient": "Protein", "q4_ratio": 2.0}
    init_state(defaults)
    nutrient_list = sorted(ndata["nutrient"].unique())
    c1, c2, c3 = st.columns([2, 1, 1])
    nutrient = c1.selectbox("Nutrient", nutrient_list, key="q4_nutrient")
    cutoff = c2.number_input("Minimum ratio to group median", 1.0, 20.0, step=0.5, key="q4_ratio")
    with c3:
        st.write("")
        reset_button(defaults)
    st.write(f"Foods with at least {cutoff:g}× their food group's median **{nutrient}** content.")

    sub = ndata[ndata["nutrient"] == nutrient].copy()
    sub["fg_median"] = sub.groupby("fgroup")["value"].transform("median")
    sub["ratio"] = sub["value"] / sub["fg_median"]
    high = sub[(sub["fg_median"] > 0) & (sub["ratio"] >= cutoff)]

    quiz_note(nutrient == defaults["q4_nutrient"] and cutoff == defaults["q4_ratio"])
    if high.empty:
        st.info("No foods meet this cutoff. Lower the ratio or pick another nutrient.")
        return
    summary = high.groupby("fgroup").agg(n_foods=("ratio", "size"), max_ratio=("ratio", "max"))
    top = (high.loc[high.groupby("fgroup")["ratio"].idxmax(), ["fgroup", "food", "value"]]
               .set_index("fgroup").rename(columns={"food": "top_food", "value": "top_value"}))
    answer = summary.join(top).sort_values(["n_foods", "max_ratio"], ascending=False).round({"max_ratio": 2})
    unit = sub["units"].iloc[0]

    fig = px.bar(answer.reset_index(), x="n_foods", y="fgroup", orientation="h",
                 hover_data=["max_ratio", "top_food"], color_discrete_sequence=[COBALT],
                 title=f"Number of foods at ≥ {cutoff:g}× the group median, by food group")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, yaxis_title=None, height=520)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Answer")
    st.dataframe(answer, width="stretch",
                 column_config={"top_value": st.column_config.NumberColumn(f"top_value ({unit})")})
    download(answer, "quiz4_answer.csv")
    if nutrient == "Protein":
        st.caption("Data-quality notes: Beverages' max ratio (~359×) comes from a group median of only 0.07 g. "
                   "The 'Spices, cinnamon, ground' record (id 1032) lists 38.46 g protein, far above typical "
                   "cinnamon, which suggests a mislabeled record in the source data.")


def quiz5():
    st.title("Quiz 5 · 2012 FEC Contributions")
    st.write("Obama vs. Romney share of donations by state, with each state's top-donating occupation.")
    defaults = {"q5_min": 100_000, "q5_n": 5, "q5_sort": "Obama, Barack"}
    init_state(defaults)
    c1, c2, c3, c4 = st.columns(4)
    min_total = c1.number_input("State total must exceed ($)", 0, 5_000_000, step=50_000, key="q5_min")
    n = c2.slider("States to list", 3, 15, key="q5_n")
    sort_by = c3.radio("Rank by share of", ["Obama, Barack", "Romney, Mitt"], key="q5_sort")
    with c4:
        st.write("")
        reset_button(defaults)

    mrbo = load_fec()
    totals = mrbo.pivot_table("contb_receipt_amt", index="contbr_st", columns="cand_nm",
                              aggfunc="sum", fill_value=0)
    totals = totals[totals.sum(axis=1) > min_total]
    percent = totals.div(totals.sum(axis=1), axis=0)
    occ_sums = mrbo.groupby(["contbr_st", "contbr_occupation"])["contb_receipt_amt"].sum()
    top_occ = (occ_sums.reset_index().sort_values("contb_receipt_amt", ascending=False)
               .drop_duplicates("contbr_st").set_index("contbr_st")["contbr_occupation"]
               .rename("top_occupation"))
    result = percent.join(top_occ)
    answer = result.sort_values(sort_by, ascending=False).head(n).round(3)

    quiz_note(min_total == defaults["q5_min"] and n == defaults["q5_n"] and sort_by == defaults["q5_sort"])
    left, right = st.columns([3, 2])
    with left:
        map_df = result.reset_index()
        fig = px.choropleth(map_df, locations="contbr_st", locationmode="USA-states", scope="usa",
                            color="Obama, Barack", color_continuous_scale=["#C8102E", "#F2F2F2", "#1F4FB5"],
                            range_color=(0, 1), hover_data=["top_occupation"],
                            labels={"Obama, Barack": "Obama share"},
                            title=f"Obama share of Obama + Romney donations ({len(result)} states/territories)")
        fig.update_layout(coloraxis_colorbar_tickformat=".0%", height=440, margin={"l": 0, "r": 0})
        st.plotly_chart(fig, width="stretch")
        st.caption("Territories and military mail codes (e.g. PR, AE, AP) are in the table but not on the map.")
    with right:
        st.subheader("Answer")
        st.dataframe(answer, width="stretch")
        download(answer, "quiz5_answer.csv")
    with st.expander("All qualifying states"):
        st.dataframe(result.sort_values(sort_by, ascending=False).round(3), width="stretch")


pg = st.navigation([
    st.Page(overview, title="Overview", icon="🏠", default=True),
    st.Page(quiz1, title="Q1 · Bitly", icon="🔗", url_path="bitly"),
    st.Page(quiz2, title="Q2 · MovieLens", icon="🎬", url_path="movielens"),
    st.Page(quiz3, title="Q3 · Baby Names", icon="👶", url_path="babynames"),
    st.Page(quiz4, title="Q4 · USDA Food", icon="🥦", url_path="usda"),
    st.Page(quiz5, title="Q5 · FEC 2012", icon="🗳️", url_path="fec"),
])
pg.run()
