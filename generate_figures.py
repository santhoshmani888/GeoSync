"""Regenerate GitHub figures from the archived pilot measurements."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

import replay
from paired import compare

OUT = Path(__file__).resolve().parent / "figures"
INK, TEAL, RED, BLUE = "#152942", "#00776D", "#BB482C", "#5556AB"
MUTED, LIGHT = "#50637A", "#E3EAF1"
plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": LIGHT,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def page(label, heading, height):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.04, 1-.36/height, label, color=TEAL, weight="bold", fontsize=11)
    fig.text(.04, 1-.79/height, heading, weight="bold", fontsize=19)
    return fig


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=155)
    plt.close(fig)


def reference():
    fig = page("REFERENCE SHEET    /    RGB     •     25 FPS", "Two edited frames reach six scoring windows", 5.65)
    ax = fig.add_axes([.03, .05, .94, .76])
    ax.set(xlim=(-3, 11), ylim=(-.7, 9.4))
    ax.axis("off")
    trace = [r for r in replay.read("rgb.csv") if int(r["affected"])]
    starts = [int(r["window_start"]) for r in trace]
    assert starts == list(range(94, 100))
    u = np.linspace(-1, 1, 75)
    for j, frame in enumerate(range(94, 104)):
        edit = frame in (98, 99)
        x = j+.5
        ax.text(x, 9, frame, ha="center", weight="bold", color=RED if edit else MUTED)
        for y, variant in [(8, False), (6.8, True)]:
            changed = variant and edit
            ax.add_patch(FancyBboxPatch((j+.05,y-.50),.9,1,boxstyle="round,pad=0.009,rounding_size=.08",
                                        fc="#FDE7DA" if changed else "#EDF3F7", ec="none"))
            # Illustrative aperture only. No pixel data or fitted landmarks.
            gap = .13 if changed else [.22,.19,.12,.06,0,0,.11,.17,.2,.2][j]
            h = (1-u*u)
            ax.fill_between(x+.34*u, y-(.13+gap)*h, y+(.13+gap)*h, color="#C17B70")
            ax.fill_between(x+.34*u, y-gap*h, y+gap*h, color=INK)
            ax.plot(x+.34*u,y+gap*h,color=INK,lw=1)
    for y, text in [(9,"Frame"),(8,"Original"),(6.8,"Edited"),(5.6,"Window start")]:
        ax.text(-2.85,y,text,va="center",weight="bold")
    ax.text(10.95,5.6,"Drop",ha="right",va="center",weight="bold")
    for i, r in enumerate(trace):
        y = 4.8-i*.8
        ax.text(-2.85,y,starts[i],va="center")
        for j in range(i,i+5):
            ax.add_patch(FancyBboxPatch((j+.04,y-.25),.92,.5,boxstyle="round,pad=0.01,rounding_size=.05",
                                        fc=RED if j in (4,5) else "#97CCCA", ec="none"))
        ax.text(10.95,y,f"{float(r['reward_drop']):+.2f}",ha="right",va="center",weight="bold")
    ax.text(-2.85,-.54,"Mouth shapes are schematic. Each row shows five frames. Scores use the selected +120 ms shift.",color=MUTED,fontsize=11)
    save(fig,"reference")


def phases():
    rows = [r for r in replay.mesh() if r["strict"]]
    fig = page("01    /    MESH     •     PLRS", "Five of 20 pairs change preference across sampling phases", 5.1)
    ax = fig.add_axes([.13,.23,.84,.54])
    for j, row in enumerate(rows):
        for i, key in enumerate(["dense"] + [f"phase{k}" for k in range(5)]):
            y = -i - .36*(i>0)
            pos = row[key] > 0
            ax.add_patch(FancyBboxPatch((j-.44,y-.42),.88,.84,boxstyle="round,pad=0,rounding_size=.09",
                                        fc=TEAL if pos else RED,ec="none"))
            ax.text(j,y,"+" if pos else "−",color="white",ha="center",va="center",weight="bold")
    ax.set(xlim=(-.6,len(rows)-.4),ylim=(-6,.65))
    ax.set_xticks(range(len(rows)),[r["clip"] for r in rows],fontsize=10)
    ax.set_yticks([0,-1.36,-2.36,-3.36,-4.36,-5.36],["Dense"]+[f"Phase {i}" for i in range(5)])
    ax.spines["bottom"].set_visible(False)
    fig.text(.04,.065,"+   Original scores higher",color=TEAL,weight="bold")
    fig.text(.35,.065,"−   Edit scores higher",color=RED,weight="bold")
    fig.text(.66,.065,"Each column is one strict pair.",color=MUTED)
    save(fig,"phases")


def offsets():
    rows = replay.read("reported_offsets.csv")
    fig = page("02    /    RGB     •     SYNCNET", "The same lip edit switches sign when the audio shifts", 5.3)
    ax = fig.add_axes([.11,.21,.82,.49])
    ax.grid(axis="y",color=LIGHT)
    ax.axhline(0,color=MUTED, lw=1)
    x = [int(r["shift_ms"]) for r in rows]
    for key, color, label, marker in [("bilabial",TEAL,"Closure edit","o"),("nonbilabial",BLUE,"Vowel edit","s"),("sham",RED,"Blur sham","D")]:
        y = [float(r[key]) for r in rows]
        ax.plot(x,y,color=color,lw=2.5,marker=marker,ms=8,label=label)
        if key=="bilabial":
            for j in [0,2]:
                ax.annotate(f"{y[j]:+.3f}",(x[j],y[j]),xytext=(60,-11) if j==0 else (1,12),textcoords="offset points",color=color,ha="center",weight="bold")
    ax.set(xticks=x,ylim=(-1.6,4.5),ylabel="Mean local reward drop",xlabel="Audio shift (ms)")
    ax.legend(ncol=3,frameon=False,loc="lower left",bbox_to_anchor=(-.04,1.01))
    fig.text(.04,.045,"All conditions use one clip. Lines connect the four tested shifts. Positive values favor the original.",color=MUTED,fontsize=11)
    save(fig,"offsets")


def decoder():
    data = {}
    for r in replay.read("latent.csv"):
        if r["family"]=="donor" and float(r["fraction"])==1:
            data.setdefault(r["clip"],{})[r["method"]] = float(r["recovery"])
    delta = sorted(100*(v["decoder_aware"]-v["coordinate_pooling"]) for v in data.values())
    stats = compare()
    fig = page("03    /    FROZEN DECODER     •     LTX-2", "Decoder sensitivity beats pooling on 11 of 20 cases", 5.2)
    ax = fig.add_axes([.12,.24,.84,.53])
    ax.grid(axis="y",color=LIGHT)
    ax.set_axisbelow(True)
    ax.axhline(0,color=MUTED,lw=1)
    for i,d in enumerate(delta):
        if d:
            ax.bar(i,d,color=TEAL if d>0 else RED,width=.76)
        else:
            ax.plot(i,0,"o",color=MUTED)
    ax.set(xticks=[],xlabel="Cases ordered by recovery difference",ylabel="Difference (percentage points)")
    lo,hi = stats["interval_pp"]
    fig.text(.04,.062,f"Mean {stats['mean_pp']:+.2f} pp     /     95% speaker bootstrap interval [{lo:.2f}, {hi:+.2f}] pp     /     6 losses, 3 ties, 11 wins",color=MUTED)
    save(fig,"decoder")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    reference()
    phases()
    offsets()
    decoder()
