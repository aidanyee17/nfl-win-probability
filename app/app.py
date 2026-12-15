"""NFL win probability website (Streamlit).

It only READS files, it never runs the models:
  data/games/*.csv, data/games/index.csv   made by src/make_game_csvs.py
  any CSV the live tracker writes           python src/live.py --game <id> --csv data/live.csv
  reports/                                  results and charts from the training scripts

Run (from the repo root):  streamlit run app/app.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
GAMES_DIR = ROOT / "data" / "games"
INDEX_FILE = GAMES_DIR / "index.csv"
REPORTS = ROOT / "reports"
LIVE_REFRESH_SECONDS = 10

# Colors (same as the report charts): one per model step
STEPS = {   # column (home team's view) -> label, color, line style, shown by default
    "home_xgb": ("XGBoost alone", "#257de0", "dash", False),
    "home_lstm": ("+ LSTM", "#00b894", "dot", False),
    "home_final": ("+ late-game (final)", "#f47230", "solid", True),
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NEEDED = {"period", "clock_seconds", "home_team", "away_team", "posteam", "xgb_wp", "lstm_wp",
          "home_final_wp", "description"}   # columns a tracker CSV has


# ---------------------------------------------------------------- data

def period_name(period):
    return f"Q{period}" if period <= 4 else ("OT" if period == 5 else f"OT{period - 4}")


@st.cache_data
def read_game_csv(path: str, modified: float):
    """Read a tracker CSV and add what the charts need. `modified` (the file's
    change time) makes Streamlit re-read the file when it changes."""
    df = pd.read_csv(path)
    if df.empty:
        return df
    missing = NEEDED - set(df.columns)
    if missing:
        raise ValueError(f"not a live tracker CSV (missing {', '.join(sorted(missing))})")
    home = df["posteam"] == df["home_team"]

    def home_view(col):
        return np.where(home, df[col], 1 - df[col]) * 100

    df["home_xgb"] = home_view("xgb_wp")
    df["home_lstm"] = home_view("lstm_wp")
    df["home_final"] = df["home_final_wp"] * 100

    # Game time in minutes: 0-60 for regulation, then overtime
    ot_length = 900 if (df.loc[df["period"] >= 5, "clock_seconds"] > 600).any() else 600
    regulation = (df["period"] - 1) * 15 + (900 - df["clock_seconds"]) / 60
    overtime = 60 + (df["period"] - 5) * ot_length / 60 + (ot_length - df["clock_seconds"]) / 60
    df["minute"] = np.where(df["period"] <= 4, regulation, overtime)

    df["time"] = [("Halftime" if h else f"{period_name(p)} {c // 60}:{c % 60:02d}")
                  for p, c, h in zip(df["period"], df["clock_seconds"], df["halftime"])]
    df["score"] = (df["away_team"] + " " + df["away_score"].astype(str) + " - " +
                   df["home_team"] + " " + df["home_score"].astype(str))
    df["ball"] = df["posteam"] + " ball, " + df["situation"].fillna("")
    df["description"] = df["description"].fillna("").astype(str)
    return df.reset_index(drop=True)


def load_game(path: Path):
    return read_game_csv(str(path), path.stat().st_mtime)


def is_tracker_csv(path: Path):
    try:
        return NEEDED <= set(pd.read_csv(path, nrows=0).columns)
    except Exception:
        return False


@st.cache_data
def read_index(modified: float):
    return pd.read_csv(INDEX_FILE)


def pct(x):
    return f"{x:.1f}%"


# ---------------------------------------------------------------- chart

def win_prob_chart(df, show, selected=None, height=430):
    """Home team's win probability over game time, with the chosen model steps."""
    home = df["home_team"].iloc[0]
    fig = go.Figure()
    hover_data = np.stack([df["time"], df["score"], df["ball"],
                           df["description"].str.slice(0, 90)], axis=-1)
    for col, (label, color, dash, _) in STEPS.items():
        if col not in show:
            continue
        fig.add_trace(go.Scatter(
            x=df["minute"], y=df[col], name=label, mode="lines",
            line=dict(color=color, width=3 if col == "home_final" else 2, dash=dash, shape="hv"),
            customdata=hover_data,
            hovertemplate=(f"<b>{label}: {home} %{{y:.1f}}%</b><br>%{{customdata[0]}} · %{{customdata[1]}}"
                           "<br>%{customdata[2]}<br><i>%{customdata[3]}</i><extra></extra>"),
        ))

    # 50% line and quarter lines
    fig.add_hline(y=50, line=dict(color=MUTED, width=1))
    last = max(60, float(df["minute"].max()))
    for minute, name in [(15, "Q2"), (30, "Q3"), (45, "Q4"), (60, "OT")]:
        if minute < last:
            fig.add_vline(x=minute, line=dict(color=GRID, width=1.5))
            fig.add_annotation(x=minute, y=100, text=name, showarrow=False, yshift=10,
                               font=dict(color=MUTED, size=12))
    if selected is not None:
        row = df.iloc[selected]
        fig.add_vline(x=row["minute"], line=dict(color=INK, width=1, dash="dot"))
        fig.add_trace(go.Scatter(x=[row["minute"]], y=[row["home_final"]], mode="markers",
                                 marker=dict(color="#f47230", size=11, line=dict(color="white", width=2)),
                                 hoverinfo="skip", showlegend=False))

    fig.update_layout(
        height=height, margin=dict(l=60, r=40, t=50, b=10),
        plot_bgcolor="white", paper_bgcolor="white", hovermode="closest",
        font=dict(color=INK, size=13), hoverlabel=dict(font_size=13),
        legend=dict(orientation="h", y=-0.15, x=0),
        title=dict(text=f"{home} (home) win probability", font=dict(size=16, color=INK), x=0),
    )
    fig.update_yaxes(range=[0, 100], ticksuffix="%", gridcolor=GRID, zeroline=False,
                     tickfont=dict(color=MUTED))
    ticks = [0, 15, 30, 45, 60] + ([last] if last > 60 else [])
    fig.update_xaxes(range=[0, last], tickvals=ticks, gridcolor=GRID, showgrid=False,
                     tickfont=dict(color=MUTED), title=dict(text="Game time", font=dict(color=MUTED)),
                     ticktext=["Kickoff", "Q2", "Half", "Q4", "End Q4"] + (["End"] if last > 60 else []))
    return fig


def play_card(df, i):
    """The situation after play i: time, score, play, win % for both teams."""
    row = df.iloc[i]
    home, away = row["home_team"], row["away_team"]
    c1, c2, c3, c4 = st.columns([1.1, 1.4, 1, 1])
    c1.metric("Time", row["time"])
    c2.metric("Score", f"{away} {row['away_score']} - {home} {row['home_score']}")
    prev = df["home_final"].iloc[i - 1] if i > 0 else None
    c3.metric(f"{home} win %", pct(row["home_final"]),
              delta=f"{row['home_final'] - prev:+.1f} pts" if prev is not None else None)
    c4.metric(f"{away} win %", pct(100 - row["home_final"]))
    st.markdown(f"**{row['ball']}**")
    if row["description"]:
        st.caption(f"Last play: {row['description']}")
    late = f" · + late-game {pct(row['home_final'])} for {home}" if pd.notna(row.get("late_wp")) else ""
    st.caption(f"Steps for {home}: XGBoost {pct(row['home_xgb'])} · + LSTM {pct(row['home_lstm'])}{late}")


def biggest_swings(df, n=5):
    """The n plays that moved the home team's (final) win probability the most."""
    swing = df["home_final"].diff()
    top = swing.abs().nlargest(n).index
    home = df["home_team"].iloc[0]
    return pd.DataFrame({
        "Time": df.loc[top, "time"],
        "Score after": df.loc[top, "score"],
        "Play": df.loc[top, "description"],
        f"{home} win % before → after": [f"{pct(df['home_final'][i - 1])} → {pct(df['home_final'][i])}"
                                         for i in top],
        "Swing": [f"{swing[i]:+.1f} pts" for i in top],
    }).reset_index(drop=True)


def step_checkboxes(key):
    cols = st.columns(len(STEPS))
    return [col for (col, (label, _, _, default)), box in zip(STEPS.items(), cols)
            if box.checkbox(label, value=default, key=f"{key}-{col}")]


# ---------------------------------------------------------------- pages

def page_replay():
    st.header("Game replay")
    if not INDEX_FILE.exists():
        st.warning("No games yet. Make them with: `python src/make_game_csvs.py`")
        return
    index = read_index(INDEX_FILE.stat().st_mtime)
    labels = {r.game_id: (f"{r.date} · Wk {r.week} · {r.away_team} {r.away_score} @ "
                          f"{r.home_team} {r.home_score} — {r.note}") for r in index.itertuples()}
    game_id = st.selectbox("Game", list(labels), format_func=labels.get)
    path = GAMES_DIR / f"{game_id}.csv"
    if not path.exists():
        st.error(f"{path.name} is missing. Run: python src/make_game_csvs.py {game_id}")
        return
    df = load_game(path)
    game = index[index["game_id"] == game_id].iloc[0]
    winner = game["home_team"] if game["home_score"] > game["away_score"] else game["away_team"]
    st.markdown(f"**Final: {game['away_team']} {game['away_score']} - {game['home_team']} "
                f"{game['home_score']}** ({winner} won) · {game['note']}")

    show = step_checkboxes("replay")
    i = st.slider("Scrub through the game (play number)", 1, len(df), len(df), key=f"slider-{game_id}") - 1
    st.plotly_chart(win_prob_chart(df, show, selected=i), width="stretch", theme=None)
    play_card(df, i)

    st.subheader("Biggest swings")
    st.dataframe(biggest_swings(df), hide_index=True, width="stretch")


def page_live():
    st.header("Live game")
    st.markdown("Start the tracker for a live game in a terminal (from the project folder), "
                "then pick its CSV below. This page re-reads the file every "
                f"{LIVE_REFRESH_SECONDS} seconds.")
    st.code("source .venv/bin/activate\n"
            "python src/live.py                                # pick one of today's games\n"
            "python src/live.py --game <ESPN game id> --csv data/live.csv", language="bash")

    found = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "data").glob("*.csv")
                   if is_tracker_csv(p))
    options = found + ["Other file..."]
    default = options.index("data/live.csv") if "data/live.csv" in options else 0
    choice = st.selectbox("CSV the tracker is writing to", options, index=default)
    rel = st.text_input("Path (relative to the project folder)", "data/live.csv") \
        if choice == "Other file..." else choice

    show = step_checkboxes("live")

    @st.fragment(run_every=LIVE_REFRESH_SECONDS)
    def live_view():
        path = ROOT / rel
        if not path.exists():
            st.info(f"Waiting for `{rel}`. It appears once the tracker has seen the first play.")
            return
        try:
            df = load_game(path)
        except Exception as error:   # half-written file, wrong file...
            st.warning(f"Can't read `{rel}` ({error}). Trying again in {LIVE_REFRESH_SECONDS} s.")
            return
        if df.empty:
            st.info("The file has no plays yet.")
            return
        st.caption(f"Updated {time.strftime('%H:%M:%S')} · {len(df)} plays · file changed "
                   f"{time.strftime('%H:%M:%S', time.localtime(path.stat().st_mtime))}")
        st.plotly_chart(win_prob_chart(df, show, selected=len(df) - 1), width="stretch", theme=None)
        st.subheader("Latest play")
        play_card(df, len(df) - 1)

    live_view()


def results_table(results, old=None):
    rows = []
    for name, r in results.items():
        row = {"Model": name, "Log loss": f"{r['log_loss']:.4f}", "Accuracy": pct(100 * r["accuracy"])}
        if old and name in old:
            row["Log loss (2021-24 data)"] = f"{old[name]['log_loss']:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def page_results():
    st.header("Model results")
    st.markdown(
        "- **Log loss** measures how good the probabilities are; lower is better, and "
        "confident wrong guesses are punished hardest.\n"
        "- **Calibration** asks whether the numbers mean what they say: of all the plays where "
        "a model says 70%, about 70% should end in a win (points on the diagonal).\n"
        "- **Accuracy** is how often the team given more than 50% actually won.")

    st.subheader("Whole game: 228 test games (2021–2024) the models never trained on")
    new = json.loads((REPORTS / "results.json").read_text())
    old = json.loads((REPORTS / "results_2021_2024.json").read_text())["results"]
    st.dataframe(results_table(new["results"], old), hide_index=True, width="stretch")
    st.caption(f"{new['test_plays']:,} plays. The models were trained on 2006–2025 "
               "(the last column: the first version, trained on 2021–2024 only). "
               "nflverse's wp and vegas_wp are nflverse's own models, for comparison.")
    c1, c2 = st.columns(2)
    c1.image(str(REPORTS / "calibration_lstm.png"), caption="Calibration: XGBoost vs XGBoost + LSTM")
    c2.image(str(REPORTS / "learning_curve_lstm.png"),
             caption="Learning curve: the LSTM needs about 3,700 games to beat XGBoost, then levels off")

    st.subheader("Last 3 minutes + overtime: all of 2025, held out")
    late = json.loads((REPORTS / "late_results.json").read_text())
    st.dataframe(results_table(late["late_window"]), hide_index=True, width="stretch")
    st.caption("3,321 plays from 284 games in 2025, a season the late-game model never saw. "
               "'Main model alone' is XGBoost.")
    c1, c2 = st.columns(2)
    c1.image(str(REPORTS / "late_calibration.png"), caption="Late-game calibration, 2025")
    c2.image(str(REPORTS / "late_feature_importance.png"),
             caption="What the late-game model relies on (momentum inputs didn't help and were dropped)")
    st.image(str(REPORTS / "late_games.png"),
             caption="The 2025 games the late-game model changed most: last 5 minutes")


def page_how():
    st.header("How it works")
    st.markdown("""
After every play, three models estimate the chance that the team with the ball wins.
Each one starts from the one before and adds what it knows.

**1. XGBoost: the current situation.**
It looks only at this moment: the score, time left, down and distance, field
position, timeouts, home field, who gets the 2nd-half kickoff, and the Vegas
betting line. It learned from about 800,000 plays (2006–2025), with recent
seasons counting more. Its answer is a *score*: positive means the team with
the ball is more likely to win.

**2. LSTM: the recent plays.**
An LSTM is a neural network that reads things in order and remembers what came
before. It reads the last 10 plays (what happened on each: yards, play type,
turnovers, first downs) and adds a small **correction** to XGBoost's score.
It starts at zero, so it can only nudge XGBoost where the recent plays tell
it something the current situation doesn't.

**3. Late-game model: the last 3 minutes.**
Late in a close game, small details decide everything: can the leading team kneel
out the clock, is the team with the ball in field goal range, how many
timeouts are left for the clock that's left. A specialist model, trained only on
the last 3 minutes and overtime, adds its own correction to XGBoost's score.
It takes over gradually between 3:30 and 3:00 left, so the number doesn't jump.

**How they add up**
""")
    st.code("before 3:30 left in Q4:   win prob = sigmoid(XGBoost score + LSTM correction)\n"
            "from 3:00 left, and OT:   win prob = sigmoid(XGBoost score + late-game correction)\n"
            "3:30 to 3:00:             a blend of the two, sliding from the first to the second",
            language="text")
    st.markdown("""
*sigmoid* turns a score into a probability between 0% and 100%.

The late-game model replaces the LSTM instead of adding to it, because it was
trained on top of XGBoost alone. Every model was tested on games it never saw
(see **Model results**).

**Where the numbers on this site come from:** the live tracker (`src/live.py`)
runs the models on ESPN's play-by-play and saves every play's numbers to a CSV.
This site only reads those files.
""")


PAGES = {"Game replay": page_replay, "Live game": page_live,
         "Model results": page_results, "How it works": page_how}


def main():
    st.set_page_config(page_title="NFL Win Probability", page_icon="🏈", layout="wide")
    st.sidebar.title("NFL Win Probability")
    page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
    st.sidebar.caption("Win probability after every play, from XGBoost, an LSTM and a "
                       "late-game model. The site reads the live tracker's CSV files.")
    PAGES[page]()


main()
