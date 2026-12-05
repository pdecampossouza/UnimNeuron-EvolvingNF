"""Streamlit demo: the rules of UnimNeuron-Safe along the stream.

The animation is built with Plotly, so play, pause and the slider run in the
browser without rerunning the script.

Run: streamlit run demo/app.py
Optional, to open every combination without waiting: python demo/precompute.py
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from runs import LIMITS, POLICIES, SCENARIOS, STEP, key, load_cache, run, stream
from rule_videos import BG, CLASS_COLOURS, NAVY, RECENT  # noqa: E402  (runs sets the import path)

st.set_page_config(page_title="UnimNeuron-Safe · regras", layout="wide")

SPEEDS = {"Lenta": 160, "Normal": 80, "Rápida": 35}  # milliseconds per frame
ANGLES = np.linspace(0, 2 * np.pi, 41)


@st.cache_resource
def cached_runs():
    return load_cache()


@st.cache_data(show_spinner=False)
def get_run(scenario, limit, policy):
    saved = cached_runs().get((scenario, limit, policy))
    return saved if saved is not None else run(scenario, limit, policy)


@st.cache_data(show_spinner=False)
def get_stream(scenario):
    return stream(scenario)


def number(value):
    return f"{value:,}".replace(",", " ")


def concept_at(concepts, sample):
    label = concepts[0][1]
    for start, name in concepts:
        if sample > start:
            label = name
    return label


def circles(rules, cls, old):
    xs, ys = [], []
    for centre, sigma, c, is_old in rules:
        if c == cls and is_old == old:
            xs += list(centre[0] + sigma * np.cos(ANGLES)) + [None]
            ys += list(centre[1] + sigma * np.sin(ANGLES)) + [None]
    return xs, ys


def frame_traces(frame, short_lived, x, y, concepts, show_old):
    end = frame["sample"]
    recent = slice(max(0, end - RECENT), end)
    traces = [go.Scatter(x=x[recent, 0], y=x[recent, 1], mode="markers", hoverinfo="skip",
                         marker=dict(size=5, opacity=0.5,
                                     color=[CLASS_COLOURS[c] for c in y[recent]]))]
    for cls in (0, 1):
        for old in (False, True):
            cx, cy = circles(frame["rules"], cls, old)
            traces.append(go.Scatter(x=cx, y=cy, mode="lines", hoverinfo="skip",
                                     line=dict(color=CLASS_COLOURS[cls], width=4.5 if old else 2)))
    centres = np.array([r[0] for r in frame["rules"]]).reshape(-1, 2)
    traces.append(go.Scatter(x=centres[:, 0], y=centres[:, 1], mode="markers",
                             marker=dict(size=6, color=NAVY), hoverinfo="skip"))
    gone = np.array([c for s, c in short_lived if end - STEP < s <= end]).reshape(-1, 2)
    traces.append(go.Scatter(x=gone[:, 0], y=gone[:, 1], mode="markers", hoverinfo="skip",
                             marker=dict(symbol="x-thin", size=11, color=NAVY,
                                         line=dict(width=2, color=NAVY))))
    items = [("Observação", number(end)), ("Conceito", concept_at(concepts, end)),
             ("Regras ativas", str(len(frame["rules"]))), ("Regras criadas", number(frame["created"]))]
    if show_old:
        items.append(("Regras do primeiro A", str(sum(r[3] for r in frame["rules"]))))
    items.append(("Macro-F1 (últimas 500)", f"{frame['f1']:.2f}".replace(".", ",")))
    traces.append(go.Scatter(
        x=[0] * len(items), y=[1 - 0.15 * i for i in range(len(items))], mode="text",
        textposition="middle right", hoverinfo="skip", xaxis="x2", yaxis="y2",
        text=[f"<span style='font-size:15px'>{label}</span><br><b>{value}</b>" for label, value in items],
        textfont=dict(size=30, color=NAVY)))
    return traces


@st.cache_data(show_spinner=False)
def build_figure(scenario, limit, policy, speed):
    frames, short_lived = get_run(scenario, limit, policy)
    x, y, concepts = get_stream(scenario)
    show_old = SCENARIOS[scenario] == "ABA"
    plotly_frames = [go.Frame(name=str(f["sample"]),
                              data=frame_traces(f, short_lived, x, y, concepts, show_old))
                     for f in frames]
    duration = SPEEDS[speed]
    play = dict(label="▶  Reproduzir", method="animate",
                args=[None, dict(frame=dict(duration=duration, redraw=False),
                                 transition=dict(duration=0), fromcurrent=True, mode="immediate")])
    pause = dict(label="❚❚  Pausa", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False),
                                    transition=dict(duration=0), mode="immediate")])
    slider = dict(
        active=0, x=0.2, len=0.8, y=-0.02, pad=dict(t=18),
        currentvalue=dict(visible=False),
        bgcolor="#e9e0d1", activebgcolor=NAVY, bordercolor=NAVY, tickcolor=NAVY,
        font=dict(color=NAVY, size=10),
        steps=[dict(label=number(f["sample"]) if i % 20 == 0 or i == len(frames) - 1 else "",
                    method="animate",
                    args=[[str(f["sample"])], dict(frame=dict(duration=0, redraw=False),
                                                   transition=dict(duration=0),
                                                   mode="immediate")])
               for i, f in enumerate(frames)])
    axis = dict(range=[0, 1], showticklabels=False, showgrid=False, zeroline=False,
                mirror=True, showline=True, linecolor=NAVY, constrain="domain", fixedrange=True)
    hidden = dict(visible=False, fixedrange=True)
    fig = go.Figure(data=plotly_frames[0].data, frames=plotly_frames)
    fig.update_layout(
        height=720, showlegend=False, paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=10, r=10, t=40, b=10), font=dict(color=NAVY),
        xaxis=dict(axis, domain=[0, 0.68]), yaxis=dict(axis, scaleanchor="x", scaleratio=1),
        xaxis2=dict(hidden, domain=[0.72, 1], range=[0, 1]),
        yaxis2=dict(hidden, anchor="x2", range=[0.05, 1.1]),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.02, xanchor="left",
                          yanchor="top", pad=dict(t=10, r=10), showactive=False,
                          bgcolor="#e9e0d1", bordercolor=NAVY, font=dict(color=NAVY, size=13),
                          buttons=[play, pause])],
        sliders=[slider])
    return fig


with st.sidebar:
    st.header("Configuração")
    scenario = st.selectbox("Cenário", list(SCENARIOS))
    limit = st.selectbox("Limite de regras", list(LIMITS))
    policy = st.selectbox("Política de remoção", list(POLICIES),
                          disabled=LIMITS[limit] is None,
                          help="Só se aplica quando há limite de regras.")
    speed = st.radio("Velocidade", list(SPEEDS), index=1, horizontal=True)
    st.caption("Seed 0. O macro-F1 é calculado nas últimas 500 observações.")

st.title("As regras ao longo do stream")

with st.spinner("A preparar a animação..."):
    fig = build_figure(*key(scenario, limit, policy), speed)

st.plotly_chart(fig, config=dict(displayModeBar=False))

legend = ("Círculo = regra ativa (centro e largura)  ·  ponto azul-escuro = centro  ·  "
          "x = regra criada e removida logo a seguir  ·  cor = classe")
if SCENARIOS[scenario] == "ABA":
    legend += "  ·  linha grossa = regra do primeiro A"
st.caption(legend)

x, y, concepts = get_stream(scenario)
with st.expander("Dados desta configuração"):
    st.write(f"Total de observações: {number(len(y))}. Mudanças de conceito: "
             + ", ".join(f"{name} a partir da observação {number(s + 1)}"
                         for s, name in concepts[1:]) + ".")
    st.write("O modelo e os dados são os mesmos das experiências "
             "(`experiments/rule_videos.py`, `src/eviction.py`, `src/streams.py`).")
