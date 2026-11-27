"""Report figures (plotly + kaleido -> PNG/SVG in outputs/figures).

Colours are the KRDS (Korea Government Design System) primitives used for public-sector
documents: one navy family ranked by lightness, neutral greys, red for failures only,
and a pale amber face for withheld judgement only. Navy #063A74 is the proposed model
or the key series, mid blue #346FB2 and light blue #90B0D5 the supporting series,
greys the baselines and references. Series drawn side by side differ in lightness, so
they stay apart in greyscale print too. Korean text uses Pretendard.

Every figure is laid out 900 px wide because the report prints it 15.9 cm wide:
1 px is then 0.0177 cm, so 16 px text prints at 8 pt and nothing is set below
that. Titles live in the report captions, not in the images.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from . import features
from .load import ROOT

FIG = ROOT / "outputs" / "figures"
PROC = ROOT / "data" / "processed"
NAVY, MID, LIGHT = "#063A74", "#346FB2", "#90B0D5"       # KRDS secondary-70 / -50 / -30
FAIL = "#D63D4A"                                          # KRDS point-50: failures only
HOLD_FACE, HOLD_LINE = "#FFE0A3", "#C78500"               # KRDS warning-10 / -40: withheld judgement only
INK, INK2, GRID, MUTED, PALE, FAINT = "#1E2124", "#464C53", "#E6E8EA", "#8A949E", "#B1B8BE", "#CDD1D5"   # KRDS gray-90/70/10/40/30/20
FONT = "Pretendard, Apple SD Gothic Neo, Malgun Gothic, Noto Sans KR, sans-serif"
WIDTH = 900
TXT, SMALL = 17, 16          # px: 8.5 pt and 8 pt at 15.9 cm
DECK_SMALL = 18              # px: small text of a slide render shown about 15 cm wide

pio.templates["kamp"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, size=TXT, color=INK), paper_bgcolor="white", plot_bgcolor="white",
    xaxis=dict(showgrid=False, zeroline=False, linecolor=GRID, ticks="outside", tickcolor=GRID,
               tickfont=dict(size=SMALL), title_font=dict(color=INK2, size=TXT), ticklabelstandoff=4),
    yaxis=dict(gridcolor=GRID, gridwidth=1, zeroline=False, showline=False,
               tickfont=dict(size=SMALL), title_font=dict(color=INK2, size=TXT), ticklabelstandoff=6, title_standoff=14),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=SMALL), bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=100, r=30, t=56, b=80), colorway=[NAVY, MID, LIGHT, MUTED, FAIL],
    uniformtext=dict(minsize=SMALL, mode="show"),       # plotly would otherwise shrink bar text to the bar
))
pio.templates.default = "kamp"
MODEL_KO = {"baseline LR (absolute)": "베이스라인 LR(절대값)", "baseline RF (absolute)": "베이스라인 RF(절대값)",
            "baseline LightGBM (absolute)": "베이스라인 LightGBM(절대값)", "deviation score (no labels)": "순간 편차 점수(비지도)",
            "LR (deviation+context+physics)": "LR(편차+맥락+물리)", "shot-cavity hinge (proposed)": "샷-캐비티 힌지(제안)",
            "EWMA deviation score (no labels)": "EWMA 편차 점수(비지도)", "LR (deviation+multiscale+context+physics)": "LR(편차+다중척도+맥락+물리)",
            "rank ensemble (EWMA score + hinge + LR)": "랭크 앙상블", "LightGBM (all families + multiscale)": "LightGBM(전체+다중척도)", "RF (all families + multiscale)": "RF(전체+다중척도)"}
PROTO_KO = {"random": "무작위 5-fold", "day": "날짜 홀드아웃", "session": "세션 홀드아웃", "forward": "시간 순방향 테스트"}
READING_KO = {"Filling_Time": "충전시간", "Injection_Time": "사출시간", "Max_Injection_Speed": "최대 사출속도",
              "Max_Injection_Pressure": "최대 사출압", "Plasticizing_Time": "계량시간", "Cycle_Time": "사이클타임",
              "Max_Back_Pressure": "최대 배압", "Average_Back_Pressure": "평균 배압", "Max_Switch_Over_Pressure": "최대 절환압",
              "Cushion_Position": "쿠션위치", "Clamp_Close_Time": "형폐시간", "Plasticizing_Position": "계량완료 위치"}


def save_deck(fig, name, w, h, scale=2):
    fig.update_layout(width=w, height=h)
    fig.write_image(FIG / f"{name}_deck.png", scale=scale)
    fig.write_image(FIG / f"{name}_deck.svg")


def save(fig, name, h=420, w=WIDTH, scale=2, deck=None):
    """Report size (900 px wide, printed 15.9 cm) and, when `deck=(w, h)` is given, a
    landscape `<name>_deck` render for a 16:9 slide."""
    FIG.mkdir(parents=True, exist_ok=True)
    fig.update_layout(width=w, height=h)
    fig.write_image(FIG / f"{name}.png", scale=scale)
    fig.write_image(FIG / f"{name}.svg")
    if deck:
        save_deck(fig, name, *deck, scale=scale)


def episode(product="cn7", session=1, rng=(0, 80), readings=("Filling_Time", "Max_Injection_Speed"), threshold=None):
    s = pd.read_csv(PROC / f"shots_labeled_{product}.csv", parse_dates=["ts"])
    X = features.build(s)
    g = s[(s.session == session) & (s.shot_in_session >= rng[0]) & (s.shot_in_session <= rng[1])]
    rows = len(readings) + 1
    units = {"Filling_Time": " (s)", "Max_Injection_Speed": " (mm/s)", "Max_Back_Pressure": " (MPa)", "Injection_Time": " (s)"}
    fmt = {"Filling_Time": ".2f", "Injection_Time": ".2f", "Max_Injection_Speed": ".1f", "Max_Back_Pressure": ".0f"}
    if threshold is None:
        threshold = json.load(open(ROOT / "outputs" / "results.json", encoding="utf-8"))[product]["alarm"]["threshold"]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                        subplot_titles=[READING_KO.get(r, r) + units.get(r, "") for r in readings]
                        + [f"편차 점수 (MAD 단위, {features.Z_CLIP:.0f}에서 상한)"])
    f, both = g[g.y == 1], g[g.n_fail == 2]
    for i, r in enumerate(readings, 1):
        fig.add_trace(go.Scatter(x=g.shot_in_session, y=g[r], mode="lines", line=dict(color=MID, width=2), name="측정값", showlegend=(i == 1)), row=i, col=1)
        fig.add_trace(go.Scatter(x=f.shot_in_session, y=f[r], mode="markers", marker=dict(color=FAIL, size=9), name="검사 불량 샷", showlegend=(i == 1)), row=i, col=1)
        # both-sided failures: the same red dot with a dark outline (rings of adjacent shots ran together)
        fig.add_trace(go.Scatter(x=both.shot_in_session, y=both[r], mode="markers", marker=dict(color=FAIL, size=11, line=dict(color=INK, width=2)), name="양쪽(LH+RH) 불량", showlegend=(i == 1)), row=i, col=1)
        fig.update_yaxes(tickformat=fmt.get(r, ""), nticks=6, row=i, col=1)
    z = X.loc[g.index, "z_abs_max"]
    ew = X.loc[g.index, "ew_abs_max"]
    fig.add_trace(go.Scatter(x=g.shot_in_session, y=z, mode="lines", line=dict(color=MUTED, width=1.5, dash="dot"), name="순간 편차 점수 max |<i>z</i>| (경보)"), row=rows, col=1)
    fig.add_trace(go.Scatter(x=g.shot_in_session, y=ew, mode="lines", line=dict(color=NAVY, width=2.2), name="EWMA 편차 점수 (모델 입력)"), row=rows, col=1)
    fig.add_hline(y=threshold, line=dict(color=INK2, dash="dash", width=1.4), row=rows, col=1)
    fig.update_yaxes(range=[0, features.Z_CLIP * 1.1], tickvals=[0, 10, 20, 30, 50], row=rows, col=1)
    fig.update_xaxes(title_text="세션 내 샷 번호", row=rows, col=1)
    fig.update_annotations(font=dict(size=SMALL, color=INK2), xanchor="left", x=0.0, yshift=4)
    fig.add_annotation(x=1.0, xref="paper", xanchor="left", y=threshold, yref=f"y{rows}", xshift=6, showarrow=False, align="left",
                       text=f"경보 임계<br>{threshold:.1f}", font=dict(size=SMALL, color=INK2))
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12 * 3 / rows - 0.04, xanchor="left", x=0, traceorder="normal",
                                  entrywidth=250, entrywidthmode="pixels"),
                      margin=dict(t=40, b=150, r=110))
    save(fig, f"episode_{product}_s{session}", h=200 * rows + 190)
    # slide render: shorter panels, so fewer y ticks and the legend set further down. A tall
    # panel stack is shown about 15 cm wide on the slide, where 16 px would print under 8 pt:
    # the small text goes up to 18 px
    for i in range(1, rows):
        fig.update_yaxes(nticks=4, row=i, col=1)
    fig.update_yaxes(tickvals=[0, 25, 50], row=rows, col=1)
    fig.update_xaxes(tickfont=dict(size=DECK_SMALL))
    fig.update_yaxes(tickfont=dict(size=DECK_SMALL))
    fig.update_annotations(font=dict(size=DECK_SMALL))
    fig.update_layout(legend=dict(y=-0.17 * 3 / rows - 0.08, font=dict(size=DECK_SMALL)), margin=dict(b=170))
    save_deck(fig, f"episode_{product}_s{session}", 880 if rows > 3 else 900, 150 * rows + 190)


def leakage(product="cn7", metric="auc"):
    t = pd.read_csv(ROOT / "outputs" / "tables" / "experiments.csv")
    t = t[(t["product"] == product) & (t.level == "shot")]
    order = ["baseline LR (absolute)", "baseline RF (absolute)", "baseline LightGBM (absolute)",
             "deviation score (no labels)", "EWMA deviation score (no labels)", "LR (deviation+multiscale+context+physics)", "shot-cavity hinge (proposed)"]
    piv = t[t.model.isin(order)].pivot(index="model", columns="protocol", values=metric).reindex(order)
    fig = go.Figure()
    names = [MODEL_KO[m] for m in piv.index]
    # values sit inside the bar ends (an outside label next to a 0.4-0.5 bar would straddle the
    # 0.5 line); a bar too short to hold its value gets it outside, in grey
    for col, c, ink in zip(["random", "day", "forward"], [PALE, MID, NAVY], [INK, "white", "white"]):
        fig.add_trace(go.Bar(y=names, x=piv[col], orientation="h", name=PROTO_KO[col], marker=dict(color=c, line=dict(width=0)),
                             text=[f"{v:.2f}" for v in piv[col]], textposition="auto", insidetextanchor="end", textangle=0,
                             insidetextfont=dict(size=SMALL, color=ink), outsidetextfont=dict(size=SMALL, color=INK2)))
    if metric == "auc":                          # chance level is 0.5 for AUC only (for AP it is the failure rate)
        fig.add_vline(x=0.5, line=dict(color=INK2, dash="dot", width=1.2), layer="below")
        fig.add_annotation(x=0.5, y=1.0, xref="x", yref="paper", yanchor="bottom", text="우연 수준 (AUC 0.5)",
                           showarrow=False, font=dict(size=SMALL, color=INK2), yshift=4)
    fig.update_layout(barmode="group", bargap=0.16, bargroupgap=0.04,
                      xaxis=dict(range=[0, 1.12], title=metric.upper(), showgrid=True, gridcolor=GRID, dtick=0.2),
                      yaxis=dict(autorange="reversed", showgrid=False, ticklabelstandoff=10),
                      legend=dict(y=1.06, traceorder="normal"), margin=dict(l=230, t=86, r=30))
    save(fig, f"leakage_{product}_{metric}", h=780, deck=(1300, 620))


def budget(product="cn7", models=("baseline RF (absolute)", "shot-cavity hinge (proposed)", "EWMA deviation score (no labels)")):
    o = pd.read_csv(ROOT / "outputs" / "oof" / f"{product}_forward.csv")
    xs = np.linspace(0.002, 0.3, 80)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs * 100, y=xs, mode="lines", line=dict(color=FAINT, dash="dot", width=2), name="무작위 검사"))
    # the EWMA score and the hinge model trace the same curve on this test; the dashed EWMA
    # line is drawn last and thinner so both stay visible
    style = {"baseline RF (absolute)": (MUTED, 2.5, "solid"), "shot-cavity hinge (proposed)": (NAVY, 5, "solid"),
             "EWMA deviation score (no labels)": (MID, 2.2, "dash")}
    for m in models:
        d = o.dropna(subset=[m]); y, p = d.y.to_numpy(), d[m].to_numpy(); order = np.argsort(-p)
        rec = [y[order[:max(1, int(round(b * len(y))))]].sum() / max(1, y.sum()) for b in xs]
        c, wdt, dash = style[m]
        fig.add_trace(go.Scatter(x=xs * 100, y=rec, mode="lines", line=dict(color=c, width=wdt, dash=dash), name=MODEL_KO[m]))
    fig.add_vline(x=2, line=dict(color=INK2, dash="dot", width=1.2), layer="below")
    # the dotted line marks the 2 % budget the report quotes; the axis carries a 2 tick for it
    fig.update_layout(xaxis=dict(title="검사하는 샷 비율 (%)", showgrid=True, gridcolor=GRID, range=[0, 30.5],
                                 tickvals=[0, 2, 5, 10, 15, 20, 25, 30]),
                      yaxis=dict(title="잡아낸 불량 샷 비율", range=[0, 1.05], tickformat=".0%"),
                      legend=dict(y=1.03, traceorder="normal"), margin=dict(t=80))
    save(fig, f"budget_{product}", h=480)


def sides():
    fig = make_subplots(rows=1, cols=2, subplot_titles=["CN7", "RG3"], horizontal_spacing=0.1)
    for i, p in enumerate(("cn7", "rg3"), 1):
        s = pd.read_csv(PROC / f"shots_labeled_{p}.csv"); f = s[s.y == 1]
        t = f.groupby("reason")[["fail_lh", "fail_rh"]].sum()
        fig.add_trace(go.Bar(x=t.index, y=t.fail_lh, name="LH 캐비티", marker_color=LIGHT, showlegend=(i == 1), text=t.fail_lh,
                             textposition="outside", cliponaxis=False, textfont=dict(size=SMALL, color=INK2)), row=1, col=i)
        fig.add_trace(go.Bar(x=t.index, y=t.fail_rh, name="RH 캐비티", marker_color=NAVY, showlegend=(i == 1), text=t.fail_rh,
                             textposition="outside", cliponaxis=False, textfont=dict(size=SMALL, color=INK2)), row=1, col=i)
    # value labels sit on the bars, so no gridlines run behind them
    fig.update_yaxes(showgrid=False, showline=True, linecolor=GRID)
    fig.update_layout(barmode="group", bargap=0.3, yaxis_title="불량 부품 수",
                      legend=dict(yanchor="bottom", y=1.12, xanchor="left", x=0), margin=dict(t=100))
    fig.update_xaxes(title_text="검수 사유")
    fig.update_yaxes(rangemode="tozero")
    fig.update_annotations(font=dict(size=TXT, color=INK), xanchor="left", yshift=6)
    for k, a in enumerate(fig.layout.annotations):
        a.x = fig.layout[f"xaxis{'' if k == 0 else k + 1}"].domain[0]
    save(fig, "sides", h=440)


def stream_status(product="cn7"):
    sc = pd.read_csv(ROOT / "outputs" / f"predictions_unlabeled_{product}.csv", usecols=["ts", "status"], parse_dates=["ts"])
    sc["month"] = sc.ts.dt.strftime("%Y-%m")
    t = pd.crosstab(sc.month, sc.status)
    months = pd.period_range(t.index.min(), t.index.max(), freq="M").strftime("%Y-%m")
    t = t.reindex(months, fill_value=0)          # months without rows stay on the axis as empty bars
    fig = go.Figure()
    for col, c, ko in [("placeholder", PALE, "placeholder 레코드(배럴 온도 0)"), ("out_of_recipe", HOLD_FACE, "학습 레시피 밖(판단 보류)"), ("scored", NAVY, "채점 대상")]:
        if col in t: fig.add_trace(go.Bar(x=t.index, y=t[col], name=ko, marker=dict(color=c, line=dict(color=HOLD_LINE if c == HOLD_FACE else c, width=1))))
    fig.update_layout(barmode="stack", bargap=0.35, yaxis=dict(title="대회 비라벨 행 수", tickformat=",d"), xaxis=dict(type="category", title="월"),
                      margin=dict(l=100),
                      legend=dict(traceorder="normal"))
    save(fig, f"stream_status_{product}", h=420)


def startup_profile(product="cn7", max_shot=80):
    s = pd.read_csv(PROC / f"shots_labeled_{product}.csv"); s["z"] = features.build(s).z_abs_max
    fig = go.Figure()
    right = 30
    try:
        thr = json.load(open(ROOT / "outputs" / "results.json", encoding="utf-8"))[product]["alarm"]["threshold"]
        fig.add_hline(y=thr, line=dict(color=INK2, dash="dash", width=1.4))
        fig.add_annotation(x=1.0, xref="paper", xanchor="left", y=thr, yref="y", text=f"경보 임계<br>{thr:.1f}",
                           showarrow=False, align="left", font=dict(size=SMALL, color=INK2), xshift=6)
        right = 100
    except Exception:
        pass
    for k, (ses, g) in enumerate(s.groupby("session")):
        g = g[g.shot_in_session <= max_shot]
        fig.add_trace(go.Scatter(x=g.shot_in_session, y=g.z, mode="lines", line=dict(color=PALE, width=1),
                                 name=f"세션별 순간 편차 점수 ({s.session.nunique()}개 세션)", showlegend=(k == 0)))
    f = s[(s.y == 1) & (s.shot_in_session <= max_shot)]
    fig.add_trace(go.Scatter(x=f.shot_in_session, y=f.z, mode="markers", marker=dict(color=FAIL, size=8), name="검사 불량 샷"))
    # no 40 gridline: it would run 1 unit under the dashed alarm line and read as a double line
    fig.update_layout(xaxis_title="세션 내 샷 번호", yaxis=dict(title=f"순간 편차 점수 max |<i>z</i>| ({features.Z_CLIP:.0f}에서 상한)",
                      range=[0, features.Z_CLIP * 1.1], tickvals=[0, 10, 20, 30, 50]), margin=dict(r=right))
    save(fig, f"startup_{product}", h=440)


def rules(product="cn7"):
    """What the hinge model learned. Values sitting on an optimiser bound (`src/hier.py`:
    tau in [0.5, 20] MAD, cavity bias in [-12, 3]) are labelled as the bound, not as an estimate."""
    r = json.load(open(ROOT / "outputs" / f"hinge_rules_{product}.json", encoding="utf-8"))
    name = lambda k: READING_KO.get(k.replace("ew_", ""), k.replace("ew_", "").replace("_", " "))
    minus = lambda v, f: format(v, f).replace("-", "−")
    w_all = pd.Series(r["weights"])
    w = w_all[w_all > 0.01].sort_values()
    tau = pd.Series(r["thresholds_MAD"])[w.index]
    cb = pd.Series(r["cavity_bias"])
    TAU_LO, B_LO = 0.5, -12.0
    fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]], row_heights=[0.4, 0.6],
                        vertical_spacing=0.22, horizontal_spacing=0.3,
                        subplot_titles=[f"편차 가중치 <i>w</i><sub><i>k</i></sub> (EWMA 편차 입력, 나머지 {len(w_all) - len(w)}개 변수는 0)",
                                        "임계값 <i>τ</i><sub><i>k</i></sub> (MAD)",
                                        "캐비티 편향 <i>b</i><sub><i>s</i></sub> (로짓)"])
    fig.add_trace(go.Bar(y=[name(k) for k in w.index], x=w.values, orientation="h", marker_color=NAVY, showlegend=False,
                         text=[f"{v:.3f}" for v in w.values], textposition="outside", cliponaxis=False,
                         textfont=dict(size=SMALL, color=INK2)), row=1, col=1)
    fig.add_trace(go.Bar(y=[name(k) for k in tau.index], x=tau.values, orientation="h", marker_color=MID, showlegend=False,
                         text=[f"{v:.1f}" + (" (하한)" if abs(v - TAU_LO) < 1e-6 else "") for v in tau.values],
                         textposition="outside", cliponaxis=False, textfont=dict(size=SMALL, color=INK2)), row=2, col=1)
    order = sorted(cb.index, reverse=True)       # horizontal bars stack upward: CN7 LH ends on top
    fig.add_trace(go.Bar(y=[k.upper().replace("-", " ") for k in order], x=cb[order].values, orientation="h",
                         marker_color=[NAVY if k.endswith("RH") else LIGHT for k in order], showlegend=False,
                         text=[minus(v, ".1f") + (" (하한)" if v <= B_LO + 1e-6 else "") for v in cb[order].values],
                         textposition="outside", cliponaxis=False, textfont=dict(size=SMALL, color=INK2)), row=2, col=2)
    fig.update_xaxes(range=[0, w.max() * 1.3], row=1, col=1)
    fig.update_xaxes(range=[0, max(tau.max(), TAU_LO) * 2.0], row=2, col=1)
    fig.update_xaxes(range=[min(cb.min(), 0) * 1.6, 0], row=2, col=2)
    fig.update_yaxes(ticklabelstandoff=10)
    fig.update_layout(bargap=0.25, margin=dict(l=150, t=48, r=40, b=40))
    fig.update_annotations(font=dict(size=19, color=INK2), xanchor="left", yshift=4)
    for a, ax in zip(fig.layout.annotations, ("xaxis", "xaxis2", "xaxis3")):
        a.x = fig.layout[ax].domain[0]
    save(fig, f"rules_{product}", h=560, deck=(1000, 460))


def reliability(product="cn7"):
    r = json.load(open(ROOT / "outputs" / f"calibration_{product}.json", encoding="utf-8"))
    t = pd.DataFrame(r["reliability"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[1e-4, 1], y=[1e-4, 1], mode="lines", line=dict(color=MUTED, dash="dot"), name="완전 보정"))
    obs = t.observed.clip(lower=1e-4)            # a bin with no failure is drawn on the bottom edge
    # labels: above-diagonal bins to the upper left, the large bin to its left, zero bins above
    # their point, the rest to the lower right; each stays next to its own marker
    pos = ["top center" if o0 == 0 else "top left" if o > p else "middle left" if n == t.n.max() else "bottom right"
           for o0, o, p, n in zip(t.observed, obs, t.mean_pred, t.n)]
    fig.add_trace(go.Scatter(x=t.mean_pred, y=obs, mode="markers+text", marker=dict(color=NAVY, size=np.sqrt(t.n) * 2 + 6),
                             text=[f"n={n:,}" for n in t.n], textfont=dict(size=SMALL, color=INK2), textposition=pos,
                             cliponaxis=False, name="구간별 관측 (힌지 모델, 원 크기 = 샷 수)"))
    fig.update_layout(xaxis=dict(type="log", title="예측 확률 (Venn-ABERS)", showgrid=False, exponentformat="power", dtick=1),
                      yaxis=dict(type="log", title="관측 불량률", showgrid=False, showline=True, linecolor=GRID, exponentformat="power", dtick=1),
                      legend=dict(traceorder="normal"))
    if (t.observed == 0).any():
        fig.add_annotation(x=0.0, y=1.0, xref="paper", yref="paper", xanchor="left", yanchor="top", xshift=8, yshift=-4,
                           text="관측 불량 0인 구간은 아래 끝(10<sup>−4</sup>)에 표시", showarrow=False,
                           font=dict(size=SMALL, color=INK2), align="left")
    save(fig, f"reliability_{product}", h=540)


def restart_rate():
    """Failed-shot rate by shots since the machine last stopped, both products."""
    from .diagnosis import restart_defect_rate
    fig = go.Figure()
    for p, name, color in (("cn7", "CN7", NAVY), ("rg3", "RG3", LIGHT)):
        r = restart_defect_rate(p)
        fig.add_trace(go.Bar(x=[str(b) for b in r.index], y=r["rate"] * 100, name=name, marker_color=color,
                             text=[f"{v * 100:.1f}%<br>({f}/{n})" for v, f, n in zip(r["rate"], r["failed"], r["shots"])],
                             textposition="outside", textfont=dict(size=SMALL)))
    fig.update_layout(barmode="group", bargap=0.3, legend=dict(traceorder="normal"))
    fig.update_xaxes(title_text="정지 후 샷 번호(직전 휴지 150초 이상이면 정지)")
    fig.update_yaxes(title_text="불량 샷 비율(%)", rangemode="tozero", range=[0, 10.5])
    save(fig, "restart_rate", h=400, deck=(1000, 560))


def all_figures():
    for p in ("cn7", "rg3"):
        leakage(p, "auc"); leakage(p, "ap"); budget(p); startup_profile(p)
    episode("cn7", 1, (0, 80)); episode("cn7", 4, (0, 60), readings=("Filling_Time", "Max_Injection_Speed", "Max_Back_Pressure")); episode("rg3", 8, (0, 36))
    sides(); restart_rate()
    for p in ("cn7", "rg3"):
        if (ROOT / "outputs" / f"predictions_unlabeled_{p}.csv").exists(): stream_status(p)
        if (ROOT / "outputs" / f"hinge_rules_{p}.json").exists(): rules(p)
        if (ROOT / "outputs" / f"calibration_{p}.json").exists(): reliability(p)


if __name__ == "__main__":
    all_figures()
    print("figures:", sorted(f.name for f in FIG.iterdir()))
