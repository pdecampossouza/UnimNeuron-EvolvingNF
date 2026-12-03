"""Short animations of the rules for the presentation.

The models are the same ones used in the experiments (instrumented Safe model and
the eviction policies of point 8). Each stream runs test-then-train, and every
few samples the centre and sigma of every active rule are saved and drawn as
circles over the most recent observations. Rules created and removed between two
frames are drawn as small crosses. Rules created in the first phase are drawn
with a thicker line in the recurring videos, to see if they survive.

Videos (results/videos/, MP4, needs ffmpeg):
  sine_limit        Sine stream, first 5,000 samples, max_rules=5 next to no limit
  drift_types       abrupt, gradual and incremental change from A to B, no limit
  recurring_aba     A-B-A, max_rules=5 next to no limit
  rule_budget       A-B-A with max_rules 5, 10, 20 and no limit
  retention         A-B-A with max_rules=5 and the support, LRU and FIFO policies

All videos use seed 0. Labels are in Portuguese because the videos go into the
slides.

Run:          python experiments/rule_videos.py
Quick check:  python experiments/rule_videos.py --quick
"""

import sys

import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Circle

from baseline_sine import PARAMETERS, ROOT, plt, sine_data
from src.eviction import RetentionSafe
from src.streams import drift_stream, recurring_stream

OUT = ROOT / "results" / "videos"
BG, NAVY = "#f3ece1", "#2f366e"
CLASS_COLOURS = ("#2878b5", "#ef765e")
RECENT = 400       # observations shown behind the rules
F1_WINDOW = 500
FPS = 20
SEED = 0
PHASE = 3000       # phase size of the recurring scenarios, as in points 6 to 8


def macro_f1(actual, pred):
    scores = []
    for c in (0, 1):
        tp = np.sum((pred == c) & (actual == c))
        fp = np.sum((pred == c) & (actual != c))
        fn = np.sum((pred != c) & (actual == c))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(scores))


def record(x, y, limit, step, policy="support", first_phase_end=None):
    """Run the stream test-then-train and keep a snapshot of the rules every `step` samples."""
    created, short_lived = [], []
    born = {}

    def on_event(row):
        if row["event"] == "create":
            created.append(row["sample"])
            born[row["rule_id"]] = row["sample"]
        elif row["event"] in ("evict", "absorbed"):
            if born.pop(row["rule_id"], None) == row["sample"]:
                short_lived.append((row["sample"], row["center"]))

    model = RetentionSafe(x.shape[1], 2, max_rules=limit, policy=policy, random_state=SEED,
                          on_event=on_event, **PARAMETERS)
    pred = np.zeros_like(y)
    frames = []
    for i in range(len(y)):
        if i:
            pred[i] = model.predict(x[i:i + 1])[0]
        model.partial_fit(x[i:i + 1], y[i:i + 1])
        if (i + 1) % step == 0 or i == len(y) - 1:
            rules = []
            for r in model.rules:
                old = first_phase_end is not None and born[model._ids[id(r)]] <= first_phase_end
                rules.append((r.center.copy(), r.sigma, int(np.argmax(r.class_counts)), old))
            window = slice(max(1, i + 1 - F1_WINDOW), i + 1)
            frames.append(dict(sample=i + 1, rules=rules, created=len(created),
                               f1=macro_f1(y[window], pred[window])))
    return frames, short_lived


def draw_panel(ax, title, frame, short_lived, x, y, step, show_old):
    end = frame["sample"]
    ax.clear()
    ax.set_facecolor(BG)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], aspect="equal")
    for side in ax.spines.values():
        side.set_color(NAVY)
    recent = slice(max(0, end - RECENT), end)
    ax.scatter(x[recent, 0], x[recent, 1], s=9, alpha=0.5,
               c=[CLASS_COLOURS[c] for c in y[recent]], lw=0)
    for centre, sigma, cls, old in frame["rules"]:
        ax.add_patch(Circle(centre, sigma, fill=False, lw=3.4 if old else 1.6,
                            alpha=0.95 if old else 0.75, color=CLASS_COLOURS[cls]))
        ax.plot(*centre, "o", ms=4, color=NAVY)
    gone = [c for s, c in short_lived if end - step < s <= end]
    if gone:
        gone = np.array(gone)
        ax.plot(gone[:, 0], gone[:, 1], "x", ms=7, mew=1.6, color=NAVY, alpha=0.7)
    info = f"regras ativas: {len(frame['rules'])}   criadas: {frame['created']}"
    if show_old:
        info += f"\ndo primeiro A: {sum(r[3] for r in frame['rules'])}   F1: {frame['f1']:.2f}"
    else:
        info += f"   F1: {frame['f1']:.2f}"
    ax.set_title(title, fontsize=18, fontweight="bold", color=NAVY, pad=60 if show_old else 32)
    ax.text(0.5, 1.015, info, transform=ax.transAxes, fontsize=13, color=NAVY,
            ha="center", va="bottom", linespacing=1.4)


def animate(name, panels, step, heading, shape=None, show_old=False, legend=None):
    """panels: {title: (frames, short_lived, x, y)}; heading(sample) gives the line on top."""
    rows, cols = shape or (1, len(panels))
    fig, axes = plt.subplots(rows, cols, figsize=(6.4 * cols, 6.6 * rows), squeeze=False)
    fig.set_layout_engine("constrained", rect=(0, 0.05 / rows, 1, 1 - 0.04 / rows))
    fig.patch.set_facecolor(BG)
    legend = legend or ("círculo = regra ativa (centro e sigma)    "
                        "x = regra criada e removida logo a seguir    cor = classe")
    fig.text(0.5, 0.01, legend, ha="center", va="bottom", fontsize=12, color=NAVY)
    OUT.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=FPS, bitrate=2400)
    n_frames = min(len(p[0]) for p in panels.values())
    with writer.saving(fig, OUT / f"{name}.mp4", dpi=150):
        for k in range(n_frames):
            for ax, (title, (frames, short_lived, x, y)) in zip(axes.flat, panels.items()):
                draw_panel(ax, title, frames[k], short_lived, x, y, step, show_old)
            fig.suptitle(heading(frames[k]["sample"]), fontsize=15, color=NAVY)
            writer.grab_frame(facecolor=BG)
    plt.close(fig)
    return {title: p[0][-1]["created"] for title, p in panels.items()}


def phase_heading(scenario, phase):
    def heading(sample):
        k = min((sample - 1) // phase, len(scenario) - 1)
        label = scenario[k]
        if k and scenario[k] in scenario[:k]:
            label += " (regressa)"
        return f"Cenário {'–'.join(scenario)} · observação {sample} · conceito {label}"
    return heading


def sine_limit(size):
    x, y = sine_data(size)
    step = size // 200
    panels = {"Limite de 5 regras": (*record(x, y, 5, step), x, y),
              "Sem limite": (*record(x, y, None, step), x, y)}
    return animate("sine_limit", panels, step, lambda s: f"Stream Sine · observação {s}")


def drift_types(size):
    position, width = size // 3, size // 3
    step = size // 240
    names = {"abrupt": "Abrupto", "gradual": "Gradual", "incremental": "Incremental"}
    panels = {}
    for kind, title in names.items():
        x, y = drift_stream(kind, size, position, width, seed=SEED)
        panels[title] = (*record(x, y, None, step), x, y)

    def heading(sample):
        stage = "A" if sample <= position else "transição" if sample <= position + width else "B"
        return f"Sem limite de regras · observação {sample} · conceito {stage}"

    return animate("drift_types", panels, step, heading,
                   legend="círculo = regra ativa (centro e sigma)    cor = classe")


def recurring(name, scenario, phase, limits=None, policies=None, shape=None):
    x, y, _ = recurring_stream(scenario, phase, SEED)
    step = len(y) // 240
    panels = {}
    for title, limit in (limits or {}).items():
        panels[title] = (*record(x, y, limit, step, first_phase_end=phase), x, y)
    for title, policy in (policies or {}).items():
        panels[title] = (*record(x, y, 5, step, policy=policy, first_phase_end=phase), x, y)
    return animate(name, panels, step, phase_heading(scenario, phase), shape=shape, show_old=True,
                   legend="círculo = regra ativa    linha grossa = regra do primeiro A    "
                          "x = regra criada e removida logo a seguir    cor = classe")


def main(quick=False):
    sine_size, drift_size, phase = (1000, 1200, 400) if quick else (5000, 6000, PHASE)
    print("sine_limit", sine_limit(sine_size), flush=True)
    print("drift_types", drift_types(drift_size), flush=True)
    print("recurring_aba", recurring("recurring_aba", "ABA", phase,
                                     limits={"Limite de 5 regras": 5, "Sem limite": None}), flush=True)
    print("rule_budget", recurring("rule_budget", "ABA", phase,
                                   limits={"5 regras": 5, "10 regras": 10, "20 regras": 20,
                                           "Sem limite": None}, shape=(2, 2)), flush=True)
    print("retention", recurring("retention", "ABA", phase,
                                 policies={"Suporte (original)": "support", "LRU": "lru",
                                           "FIFO": "fifo"}), flush=True)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
