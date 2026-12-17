"""NFL win probability website (Streamlit).

It only READS files, it never runs the models:
  data/games/*.csv, data/games/index.csv   made by src/make_game_csvs.py
  any CSV the live tracker writes           python src/live.py --game <id> --csv data/live.csv
  reports/                                  results and charts from the training scripts

Run (from the repo root):  streamlit run app/app.py
The look lives in app/style.css and .streamlit/config.toml; every Plotly chart
goes through style_fig() so they all match.
"""

import html
import json
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
GAMES_DIR = ROOT / "data" / "games"
INDEX_FILE = GAMES_DIR / "index.csv"
REPORTS = ROOT / "reports"
LIVE_REFRESH_SECONDS = 10
LIVE_STALE_SECONDS = 120   # the "Live" dot stops pulsing if the file hasn't changed for this long

# Colours (the same as app/style.css): black, white, grey, ONE accent, green/red for gains/losses
TEXT, MUTED, LINE, CARD = "#FFFFFF", "#8A8A8A", "#222222", "#121212"
ACCENT, UP, DOWN = "#4D8DFF", "#3FCF8E", "#EF6B6B"
FONT = "Inter, -apple-system, 'Segoe UI', sans-serif"

# Model steps the chart can show: pill label -> column (home team's view), colour, line style, width.
# Only the final number is coloured; the steps that lead to it are greys.
STEPS = {
    "Final": ("home_final", ACCENT, "solid", 2.5),
    "XGBoost": ("home_xgb", "#8A8A8A", "dash", 1.5),
    "+ LSTM": ("home_lstm", "#C8C8C8", "dot", 1.5),
    "+ Late-game": ("home_late", "#E6E6E6", "longdash", 1.5),
}
ZOOMS = {"Full game": 0, "2nd half": 30, "4th quarter": 45, "Last 3 min": 57}   # start minute
ROUNDS = {"WC": "Wild Card", "DIV": "Divisional", "CON": "Conference final", "SB": "Super Bowl"}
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
    df["home_late"] = home_view("late_wp") if "late_wp" in df else np.nan   # only in the last 3:30
    df["home_final"] = df["home_final_wp"] * 100

    # Game time in minutes: 0-60 for regulation, then overtime
    ot_length = 900 if (df.loc[df["period"] >= 5, "clock_seconds"] > 600).any() else 600
    regulation = (df["period"] - 1) * 15 + (900 - df["clock_seconds"]) / 60
    overtime = 60 + (df["period"] - 5) * ot_length / 60 + (ot_length - df["clock_seconds"]) / 60
    df["minute"] = np.where(df["period"] <= 4, regulation, overtime)

    df["time"] = [("Halftime" if h else f"{period_name(p)} {c // 60}:{c % 60:02d}")
                  for p, c, h in zip(df["period"], df["clock_seconds"], df["halftime"])]
    df["score"] = (df["away_team"] + " " + df["away_score"].astype(str) + " – " +
                   df["home_team"] + " " + df["home_score"].astype(str))
    df["situation"] = df["situation"].fillna("")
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


@st.cache_data
def read_json(path: str, modified: float):
    return json.loads(Path(path).read_text())


def report(name):
    path = REPORTS / name
    return read_json(str(path), path.stat().st_mtime)


# ---------------------------------------------------------------- small helpers

def esc(text):
    return html.escape(str(text))


def pct(x):
    return f"{x:.1f}%"


def signed(x):
    """+12.4% / −14.0% (a real minus sign), as a coloured span."""
    cls = "up" if x > 0.05 else "down" if x < -0.05 else "flat"
    return f'<span class="{cls}">{"+" if x >= 0 else "−"}{abs(x):.1f}%</span>'


def round_name(game):
    return ROUNDS.get(game["game_type"], f"Week {game['week']}")


def split_situation(situation):
    """'1st & 10 at BAL 28' -> ('1st & 10', 'BAL 28'); 'kickoff next' -> ('Kickoff next', '—')."""
    if " at " in situation:
        down, spot = situation.split(" at ", 1)
        return down, spot
    return (situation[:1].upper() + situation[1:]) or "—", "—"


def keep_one(key, fallback):
    """on_change for pills: clicking the selected pill again would leave none selected."""
    def restore():
        if not st.session_state[key]:
            st.session_state[key] = fallback
    return restore


# ---------------------------------------------------------------- charts

def style_fig(fig, height=360, legend=False):
    """The one look for every Plotly chart: transparent background, no gridlines,
    Inter, grey axis text, dark tooltips."""
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=MUTED, size=13),
        hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, align="left",
                        font=dict(family=FONT, color=TEXT, size=13)),
        showlegend=legend, dragmode=False,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                    font=dict(color=MUTED, size=12)),
    )
    axis = dict(showgrid=False, zeroline=False, showline=False, ticks="", automargin=True,
                tickfont=dict(color=MUTED, size=12), title_font=dict(color=MUTED, size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show_chart(fig, key=None):
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False, "scrollZoom": False})


def wrap(text, width=58, lines=2):
    parts = textwrap.wrap(text, width) or [""]
    if len(parts) > lines:
        parts = parts[:lines]
        parts[-1] = parts[-1][: width - 1] + "…"
    return "<br>".join(esc(p) for p in parts)


def time_ticks(x0, x1, last):
    """Small grey labels along the bottom: quarters, or minutes left when zoomed in."""
    vals, text = [], []
    if x1 - x0 > 8:
        for q in range(1, 5):
            vals.append((q - 1) * 15 + 7.5)
            text.append(f"Q{q}")
    else:
        for minute, label in [(57, "3:00"), (58, "2:00"), (59, "1:00"), (60, "0:00")]:
            vals.append(minute)
            text.append(label)
    if last > 60:
        vals.append((60 + last) / 2)
        text.append("OT")
    return vals, text


def win_prob_chart(df, shown, zoom, selected):
    """The home team's win probability over game time, stock-chart style."""
    home = df["home_team"].iloc[0]
    last = max(60.0, float(df["minute"].max()))
    x0, x1 = min(ZOOMS[zoom], last - 1), last
    shown = [s for s in STEPS if s in shown]
    lead = shown[0]   # the trace that carries the tooltip

    if len(shown) == 1:
        values = df[STEPS[lead][0]].map(lambda v: f"{home} {v:.1f}%")
    else:
        values = df.apply(lambda r: " · ".join(f"{s} {r[STEPS[s][0]]:.1f}%" for s in shown
                                               if pd.notna(r[STEPS[s][0]])), axis=1)
    hover = np.stack([df["time"], df["score"], values,
                      df["description"].map(wrap)], axis=-1)

    fig = go.Figure()
    for step in reversed(shown):   # the accent line last, so it sits on top
        col, color, dash, width = STEPS[step]
        is_final = step == "Final"
        fig.add_trace(go.Scatter(
            x=df["minute"], y=df[col], name=step, mode="lines",
            line=dict(color=color, width=width, dash=dash, shape="hv"),
            fill="tozeroy" if is_final else None, fillcolor="rgba(77,141,255,0.07)",
            customdata=hover if step == lead else None,
            hovertemplate=("%{customdata[0]} · %{customdata[1]}<br>%{customdata[2]}"
                           "<br><span style='color:#8A8A8A'>%{customdata[3]}</span><extra></extra>")
            if step == lead else None,
            hoverinfo=None if step == lead else "skip",
        ))

    fig.add_hline(y=50, line=dict(color="#333333", width=1, dash="dot"))
    if selected is not None:
        row = df.iloc[selected]
        fig.add_vline(x=row["minute"], line=dict(color="#444444", width=1))
        y = row[STEPS[lead][0]]
        fig.add_trace(go.Scatter(x=[row["minute"]], y=[y], mode="markers", hoverinfo="skip",
                                 showlegend=False,
                                 marker=dict(color=STEPS[lead][1], size=10,
                                             line=dict(color="#000000", width=2))))

    style_fig(fig, height=380, legend=len(shown) > 1)
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=28), legend_traceorder="reversed")
    ticks, labels = time_ticks(x0, x1, last)
    fig.update_xaxes(range=[x0, x1], tickvals=ticks, ticktext=labels)
    fig.update_yaxes(range=[-2, 102], visible=False)
    fig.update_layout(hovermode="x", hoverdistance=-1, spikedistance=-1)
    return fig


# ---------------------------------------------------------------- game view (replay and live)

def header_html(df, i, meta):
    row = df.iloc[i]
    home = row["home_team"]
    value = row["home_final"]
    if i > 0:
        change = f'{signed(value - df["home_final"].iloc[i - 1])} on the last play'
    else:
        change = '<span class="muted">First play</span>'
    return (f'<div class="wp-meta">{meta}</div>'
            f'<div class="wp-big">{value:.1f}<span class="unit">%</span>'
            f'<span class="who">{esc(home)} win probability</span></div>'
            f'<div class="wp-change">{change} <span class="muted">· {esc(row["time"])}</span></div>')


def play_card_html(df, i, title):
    row = df.iloc[i]
    down, spot = split_situation(row["situation"])
    ball = f'{row["posteam"]} ball' if pd.notna(row["posteam"]) else ""
    stats = [("Time", row["time"]), ("Score", row["score"]),
             ("Down & distance", down), ("Field position", spot)]
    cells = "".join(f'<div><div class="wp-label">{name}</div><div class="wp-value">{esc(v)}</div></div>'
                    for name, v in stats)
    desc = esc(row["description"]) or '<span class="muted">No description</span>'
    return (f'<div class="wp-card"><div class="wp-label">{title} · {esc(ball)}</div>'
            f'<div class="wp-stats">{cells}</div><div class="wp-desc">{desc}</div></div>')


def moments_html(df, n=5):
    """The n plays that moved the home team's (final) win probability the most."""
    swing = df["home_final"].diff()
    rows = "".join(
        f'<div class="wp-row"><div class="time">{esc(df.at[i, "time"])}</div>'
        f'<div class="play" title="{esc(df.at[i, "description"])}">{esc(df.at[i, "description"]) or "—"}</div>'
        f'<div class="swing">{signed(swing[i])}</div></div>'
        for i in swing.abs().nlargest(n).index)
    home = esc(df["home_team"].iloc[0])
    return (f'<div class="wp-section"><h2>Biggest moments</h2>'
            f'<p class="wp-note">The 5 plays that moved {home}\'s win probability the most.</p>'
            f'<div class="wp-list">{rows}</div></div>')


def game_view(df, key, meta, scrub=True):
    """Big number, chart, (slider), pills, current play. Returns the play shown."""
    head, chart = st.container(), st.empty()
    i = len(df) - 1
    if scrub:
        i = st.slider("Scrub through the game", 1, len(df), len(df), key=f"{key}-slider",
                      label_visibility="collapsed") - 1
    left, right = st.columns([1, 1], vertical_alignment="center")
    with left:
        shown = st.pills("Model steps", list(STEPS), selection_mode="multi", default=["Final"],
                         key=f"{key}-steps", label_visibility="collapsed",
                         on_change=keep_one(f"{key}-steps", ["Final"])) or ["Final"]
    with right:
        zoom = st.pills("Zoom", list(ZOOMS), default="Full game", key=f"{key}-zoom",
                        label_visibility="collapsed",
                        on_change=keep_one(f"{key}-zoom", "Full game")) or "Full game"
    with head:
        st.html(header_html(df, i, meta))
    with chart:
        show_chart(win_prob_chart(df, shown, zoom, i))
    st.html(play_card_html(df, i, "Current play" if scrub else "Latest play"))
    return i


# ---------------------------------------------------------------- pages

def page_replay():
    if not INDEX_FILE.exists():
        st.warning("No games yet. Make them with: `python src/make_game_csvs.py`")
        return
    index = read_index(INDEX_FILE.stat().st_mtime)
    games = {r["game_id"]: r for _, r in index.iterrows()}
    game_id = st.selectbox(
        "Game", list(games), label_visibility="collapsed",
        format_func=lambda g: (f"{games[g]['away_team']} at {games[g]['home_team']} · "
                               f"{round_name(games[g])} · {games[g]['note']}"))
    game = games[game_id]
    path = GAMES_DIR / f"{game_id}.csv"
    if not path.exists():
        st.error(f"{path.name} is missing. Run: python src/make_game_csvs.py {game_id}")
        return
    df = load_game(path)
    meta = (f'{esc(game["away_team"])} at {esc(game["home_team"])} · {esc(round_name(game))} · '
            f'Final {game["away_score"]}–{game["home_score"]}')
    game_view(df, f"replay-{game_id}", meta)
    st.html(moments_html(df))


def page_live():
    found = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "data").glob("*.csv")
                   if is_tracker_csv(p))
    with st.expander("Tracker setup", expanded=not (ROOT / "data" / "live.csv").exists()):
        st.html('<p class="wp-note">Start the live tracker in a terminal (from the project folder), '
                f'then pick its CSV. This page re-reads it every {LIVE_REFRESH_SECONDS} seconds.</p>')
        st.code("source .venv/bin/activate\n"
                "python src/live.py                                # pick one of today's games\n"
                "python src/live.py --game <ESPN game id> --csv data/live.csv", language="bash")
        options = found + ["Other file..."]
        default = options.index("data/live.csv") if "data/live.csv" in options else 0
        choice = st.selectbox("CSV the tracker is writing to", options, index=default)
        rel = st.text_input("Path (relative to the project folder)", "data/live.csv") \
            if choice == "Other file..." else choice

    @st.fragment(run_every=LIVE_REFRESH_SECONDS)
    def live_view():
        path = ROOT / rel
        waiting = '<span class="wp-live"><span class="wp-dot off"></span>Waiting</span>'
        if not path.exists():
            st.html(f'<div class="wp-card"><div class="wp-meta">{waiting}</div>'
                    f'<p class="wp-note">Waiting for <code>{esc(rel)}</code>. It appears once the '
                    'tracker has seen the first play.</p></div>')
            return
        try:
            df = load_game(path)
        except Exception as error:   # half-written file, wrong file...
            st.warning(f"Can't read `{rel}` ({error}). Trying again in {LIVE_REFRESH_SECONDS} s.")
            return
        if df.empty:
            st.html(f'<div class="wp-card"><div class="wp-meta">{waiting}</div>'
                    '<p class="wp-note">The file has no plays yet.</p></div>')
            return
        changed = path.stat().st_mtime
        fresh = time.time() - changed < LIVE_STALE_SECONDS
        status = ('<span class="wp-live"><span class="wp-dot pulse"></span>Live</span>' if fresh else
                  '<span class="wp-live"><span class="wp-dot off"></span>Not updating</span>')
        row = df.iloc[-1]
        meta = (f'{status}<span>{esc(row["away_team"])} at {esc(row["home_team"])}</span>'
                f'<span>Last updated {time.strftime("%H:%M:%S", time.localtime(changed))}</span>')
        game_view(df, "live", meta, scrub=False)

    live_view()


def stat_cards(results, ours):
    cards = "".join(
        f'<div class="wp-card wp-stat{" ours" if name == ours else ""}">'
        f'<div class="wp-label">{esc(name)}</div><div class="wp-value">{r["log_loss"]:.4f}</div>'
        f'<div class="muted">{100 * r["accuracy"]:.1f}% accuracy</div></div>'
        for name, r in sorted(results.items(), key=lambda kv: kv[1]["log_loss"]))
    return f'<div class="wp-grid">{cards}</div>'


def learning_curve_chart():
    data = report("learning_curve_lstm.json")
    pts = data["points"]
    games = [p["games"] for p in pts]
    low = [min(p["test_log_loss_by_seed"]) for p in pts]
    high = [max(p["test_log_loss_by_seed"]) for p in pts]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=games + games[::-1], y=high + low[::-1], fill="toself", mode="lines",
                             fillcolor="rgba(77,141,255,0.10)", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=games, y=[p["average"] for p in pts], mode="lines+markers",
                             name="XGBoost + LSTM", line=dict(color=ACCENT, width=2.5),
                             marker=dict(size=8, color=ACCENT, line=dict(color="#000", width=2)),
                             hovertemplate="%{x:,} games · log loss %{y:.4f}<extra></extra>"))
    fig.add_hline(y=data["xgboost_alone"], line=dict(color=MUTED, width=1, dash="dash"))
    fig.add_annotation(x=games[0], y=data["xgboost_alone"], xanchor="left", yanchor="bottom",
                       text=f"XGBoost alone {data['xgboost_alone']:.4f}", showarrow=False,
                       font=dict(color=MUTED, size=12))
    style_fig(fig, height=320)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(tickvals=games, tickformat=",", title_text="Games the LSTM trained on")
    fig.update_yaxes(tickformat=".3f", nticks=4, title_text="Log loss")
    return fig


def importance_chart(top=10):
    training = report("late_training.json")
    kept = training["importance"][training["kept"]]
    features = {k: v for k, v in kept.items() if isinstance(v, dict)}   # skip summary rows
    items = sorted(features.items(), key=lambda kv: kv[1]["gain_share"])[-top:]
    names = [k.replace("_", " ") for k, _ in items]
    share = [100 * v["gain_share"] for _, v in items]
    fig = go.Figure(go.Bar(x=share, y=names, orientation="h", marker=dict(color=ACCENT),
                           text=[f"{s:.0f}%" for s in share], textposition="outside",
                           textfont=dict(color=MUTED, size=12), cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}% of the splits' gain<extra></extra>"))
    style_fig(fig, height=360)
    fig.update_layout(margin=dict(l=10, r=30, t=10, b=0))
    fig.update_xaxes(visible=False, range=[0, max(share) * 1.15])
    fig.update_traces(marker_line_width=0)
    fig.update_layout(bargap=0.45)
    return fig


def report_image(name, key):
    path = REPORTS / name
    if path.exists():
        with st.container(key=key):
            st.image(str(path), width="stretch")
    else:
        st.caption(f"{name} is missing (made by the training scripts).")


def note(text):
    st.html(f'<p class="wp-note">{text}</p>')


def page_results():
    st.html('<h1>Model results</h1><p class="wp-intro">Every model was scored on games it never '
            'trained on. <b>Log loss</b> scores how good the probabilities are: lower is better, '
            'and confident wrong guesses cost the most.</p>')

    whole = report("results.json")
    st.html(f'<div class="wp-section"><h2>Whole game</h2><p class="wp-note">228 test games from '
            f'2021–2024 ({whole["test_plays"]:,} plays). The nflverse models are outside models, '
            'for comparison.</p>' + stat_cards(whole["results"], "XGBoost + LSTM") + '</div>')
    c1, c2 = st.columns(2, gap="large")
    with c1:
        report_image("calibration_lstm.png", "png-calibration")
        note("Calibration: when a model says 70%, that team should win about 70% of the time, "
             "so points on the diagonal are honest.")
    with c2:
        st.html('<div class="wp-label">Learning curve</div>')
        show_chart(learning_curve_chart(), key="learning-curve")
        note("The LSTM only beats XGBoost alone once it has seen about 3,700 games, then it levels off.")

    late = report("late_results.json")["late_window"]
    st.html('<div class="wp-section"><h2>Last 3 minutes and overtime</h2><p class="wp-note">'
            'All of 2025, a season the late-game model never saw (3,321 plays from 284 games). '
            '"Main model alone" is XGBoost.</p>'
            + stat_cards(late, "Main + late-game model") + '</div>')
    c1, c2 = st.columns(2, gap="large")
    with c1:
        report_image("late_calibration.png", "png-late-calibration")
        note("Late in close games the late-game model stays closer to the diagonal than the main model.")
    with c2:
        st.html('<div class="wp-label">What the late-game model looks at</div>')
        show_chart(importance_chart(), key="importance")
        note("The score and field position matter most; the momentum inputs didn't help and were dropped.")
    report_image("late_games.png", "png-late-games")
    note("The 2025 games the late-game model changed most, over their last 5 minutes.")


def page_how():
    cards = [
        ("Step 1", "XGBoost", "Reads the situation right now: score, time, down, field position, "
                              "timeouts and the betting line."),
        ("Step 2", "LSTM", "Reads the last 10 plays and nudges XGBoost when recent plays "
                           "say something the situation doesn't."),
        ("Step 3", "Late-game", "A specialist for the last 3 minutes and overtime: kneel-downs, "
                                "field goal range, timeouts against the clock."),
    ]
    steps = "".join(f'<div class="wp-card"><div class="wp-label">{a}</div>'
                    f'<div class="wp-value">{b}</div><p>{c}</p></div>' for a, b, c in cards)
    flow = ('<div class="wp-flow">'
            '<div class="wp-box">XGBoost score<span class="muted">the situation</span></div>'
            '<div class="wp-op">+</div>'
            '<div class="wp-stack">'
            '<div class="wp-box">LSTM correction<span class="muted">until 3:30 left in Q4</span></div>'
            '<div class="wp-box">Late-game correction<span class="muted">last 3:00 and overtime</span></div>'
            '</div>'
            '<div class="wp-op arrow">→</div>'
            '<div class="wp-box">sigmoid<span class="muted">score to 0–100%</span></div>'
            '<div class="wp-op arrow">→</div>'
            '<div class="wp-box accent">Win probability</div>'
            '</div>')
    st.html('<h1>How it works</h1><p class="wp-intro">After every play, three models estimate the '
            'chance that the team with the ball wins. Each one builds on the one before.</p>'
            f'<div class="wp-steps">{steps}</div>'
            '<div class="wp-section"><h2>How they add up</h2>'
            '<p class="wp-note">XGBoost gives a score; one correction is added to it; sigmoid '
            'turns the total into a probability.</p>' + flow +
            '<p class="wp-note" style="margin-top:1.25rem">Between 3:30 and 3:00 left the two '
            'corrections are blended, so the number doesn\'t jump when the late-game model takes over. '
            'It replaces the LSTM rather than adding to it, because it was trained on top of XGBoost alone.</p></div>'
            '<div class="wp-section"><h2>Where the numbers come from</h2>'
            '<p class="wp-note">The live tracker (<code>src/live.py</code>) runs the models on ESPN\'s '
            'play-by-play and saves every play to a CSV. This site only reads those files.</p></div>')


PAGES = {"Game replay": ("replay", page_replay), "Live game": ("live", page_live),
         "Model results": ("results", page_results), "How it works": ("how", page_how)}


@st.cache_resource
def stylesheet(modified: float):
    """app/style.css, read once (again only if the file changes)."""
    return (APP_DIR / "style.css").read_text()


def top_bar():
    """Site name on the left, page links on the right. The page is also in the URL (?page=live)."""
    if "nav" not in st.session_state:
        wanted = st.query_params.get("page")
        st.session_state.nav = next((name for name, (slug, _) in PAGES.items() if slug == wanted),
                                    "Game replay")
        st.session_state.page = st.session_state.nav

    def changed():
        if not st.session_state.nav:   # clicked the current page again
            st.session_state.nav = st.session_state.page
        st.session_state.page = st.session_state.nav

    with st.container(key="topbar"):
        left, right = st.columns([1, 2.2], vertical_alignment="center")
        left.html('<div class="wp-brand">Win Probability<span>NFL</span></div>')
        with right:
            st.pills("Page", list(PAGES), key="nav", on_change=changed, label_visibility="collapsed")
    page = st.session_state.nav or "Game replay"
    st.query_params["page"] = PAGES[page][0]
    return page


def main():
    st.set_page_config(page_title="NFL Win Probability", layout="centered")
    st.html(f"<style>{stylesheet((APP_DIR / 'style.css').stat().st_mtime)}</style>")
    page = top_bar()
    PAGES[page][1]()


main()
