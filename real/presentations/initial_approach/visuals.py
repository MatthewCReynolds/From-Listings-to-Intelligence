"""Chart images, rent map and photo backgrounds for the Team 24 deck.
Every figure is drawn at the exact size it occupies on the slide, so font sizes are true points."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.path.join(os.path.dirname(HERE), "photos_dl")
OUT = os.path.join(HERE, "img")
os.makedirs(OUT, exist_ok=True)

NAVY, INK, BODY, MUTED, RED = "#16243A", "#16243A", "#4A5563", "#7B8794", "#C8102E"
GRAY, GRID, SKY = "#B8C1CB", "#E3E7EC", "#8FC9EA"
DPI = 250
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.edgecolor": GRAY,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})


def frame(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=DPI)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for k in ("top", "right", "left"):
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(length=0)
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, transparent=True)
    plt.close(fig)


def pct_axis(ax, top, step):
    ax.set_ylim(0, top)
    ax.set_yticks(np.arange(0, top + 1e-9, step))
    ax.set_yticklabels([f"{v:.0f}%" for v in np.arange(0, top + 1e-9, step)], fontsize=11)
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)


def grouped(name, w, h, cats, a, b, names, colors, top, step, dec=1, legend_y=1.06):
    fig, ax = frame(w, h)
    x = np.arange(len(cats)); bw = 0.36
    for off, vals, c, n in ((-bw / 2, a, colors[0], names[0]), (bw / 2, b, colors[1], names[1])):
        bars = ax.bar(x + off, vals, bw, color=c, label=n, zorder=3)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + top * 0.012, f"{v:.{dec}f}%", ha="center", va="bottom",
                    fontsize=12, color=INK, fontweight="bold" if c == colors[1] else "normal")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=13, color=INK)
    pct_axis(ax, top, step)
    ax.legend(loc="lower left", bbox_to_anchor=(0, legend_y - 0.06), ncol=2, frameon=False, fontsize=12,
              handlelength=1.0, handleheight=1.0, labelcolor=BODY)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.1)
    save(fig, name)


# ---------- listings per quarter ----------
q = [46948, 51130, 48911, 24297, 36772, 28501, 25880, 22589, 22023, 23599, 20763, 14917,
     20048, 18524, 15292, 10063, 14801, 17661, 15127, 11803, 16050, 18760, 14576]
fig, ax = frame(7.2, 2.75)
x = np.arange(len(q))
ax.bar(x, q, 0.72, color=NAVY, zorder=3)
a21, a24 = np.mean(q[:4]), np.mean(q[12:])
ax.hlines(a21, -0.45, 3.45, color=RED, linewidth=2, zorder=4)
ax.hlines(a24, 11.55, 22.45, color=RED, linewidth=2, zorder=4)
ax.text(3.8, a21 + 2600, f"2021: ≈ {round(a21, -3)/1000:.0f}K a quarter", fontsize=12, fontweight="bold", color=INK, va="bottom")
ax.text(11.6, a24 + 9000, f"Since 2024: ≈ {round(a24, -3)/1000:.0f}K a quarter", fontsize=12, fontweight="bold", color=INK, va="bottom")
ax.set_xticks([0, 4, 8, 12, 16, 20]); ax.set_xticklabels(["2021", "2022", "2023", "2024", "2025", "2026"], fontsize=11)
ax.set_xlim(-0.7, len(q) - 0.3)
ax.set_ylim(0, 56000); ax.set_yticks([0, 20000, 40000]); ax.set_yticklabels(["0", "20K", "40K"], fontsize=11)
ax.grid(axis="y", color=GRID, linewidth=0.9); ax.set_axisbelow(True)
fig.subplots_adjust(left=0.07, right=0.995, top=0.97, bottom=0.12)
save(fig, "quarters.png")
print("2021 avg", round(a21), "since 2024 avg", round(a24))

# ---------- grouped charts ----------
M4 = ["Linear\nregression", "Decision\ntree", "Random\nforest", "Gradient\nboosting"]
grouped("income.png", 7.9, 4.45, M4, [36.0, 20.2, 20.3, 29.3], [17.7, 18.4, 19.9, 27.4],
        ["Without income", "With ZIP income"], [GRAY, NAVY], 40, 10)
grouped("tuning.png", 7.9, 4.45, M4, [12.31, 11.11, 7.06, 7.07], [12.27, 6.20, 5.66, 6.30],
        ["Default settings", "Tuned"], [GRAY, RED], 14, 2)
grouped("bedrooms.png", 7.9, 4.45, ["Studio", "1 bed", "2 beds", "3 beds", "4+ beds"], [11.3, 10.4, 9.4, 11.8, 12.2],
        [10.5, 8.7, 9.4, 12.0, 9.3], ["Comps alone", "Our model"], [GRAY, RED], 14, 2)

# ---------- split comparison (horizontal) ----------
labels = ["Random units", "Later listings", "Unseen buildings", "Later listings,\nunseen buildings", "Unseen ZIP codes"]
vals = [7.2, 8.1, 10.3, 12.0, 29.3]
cols = [GRAY, GRAY, RED, RED, GRAY]
fig, ax = frame(8.0, 4.35)
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, 0.6, color=cols, zorder=3)
for yi, v, c in zip(y, vals, cols):
    ax.text(v + 0.4, yi, f"{v:.1f}%", va="center", fontsize=13, color=INK, fontweight="bold" if c == RED else "normal")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=13, color=INK)
ax.set_xlim(0, 33); ax.set_xticks([])
ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(True); ax.spines["left"].set_color(GRAY)
fig.subplots_adjust(left=0.25, right=0.99, top=0.98, bottom=0.03)
save(fig, "split.png")

# ---------- price cuts ----------
fig, ax = frame(7.0, 4.45)
cats = ["10%+\nbelow", "3–10%\nbelow", "Within\n3%", "3–10%\nabove", "10%+\nabove"]
v = [3, 5, 6, 6, 9]; c = [GRAY] * 4 + [RED]
bars = ax.bar(range(5), v, 0.6, color=c, zorder=3)
for r, vv, cc in zip(bars, v, c):
    ax.text(r.get_x() + r.get_width() / 2, vv + 0.15, f"{vv}%", ha="center", va="bottom", fontsize=14,
            color=INK, fontweight="bold" if cc == RED else "normal")
ax.set_xticks(range(5)); ax.set_xticklabels(cats, fontsize=12, color=INK)
ax.set_ylim(0, 10.5); ax.set_yticks([])
ax.text(2, -2.15, "Asking rent compared with our estimate", ha="center", fontsize=11, color=MUTED)
fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.2)
save(fig, "pricecut.png")

# ---------- SHAP waterfall ----------
wf = [("Model average", 1914, "total"), ("Year (2026)", 221, ""), ("Restaurants within 1 km (3)", -129, ""),
      ("Full baths (1)", -114, ""), ("ZIP code 60655", -89, ""), ("Bedrooms (1)", -73, ""), ("Size (750 sq ft)", -67, ""),
      ("Dishwasher", 54, ""), ("No in-unit washer/dryer", -48, ""), ("Built 1970", -41, ""), ("25 other variables", -145, ""),
      ("Estimate", 1483, "total")]
fig, ax = frame(8.5, 4.5)
n = len(wf); level = 0
for i, (lab, v, kind) in enumerate(wf):
    yy = n - 1 - i
    if kind == "total":
        col = GRAY if i == 0 else NAVY
        ax.barh(yy, v - 1300, 0.62, left=1300, color=col, zorder=3)
        ax.text(v + 8, yy, f"${v:,}", va="center", fontsize=12, fontweight="bold", color=INK)
        level = v
        continue
    start = level; level += v
    ax.barh(yy, v, 0.62, left=start, color=NAVY if v > 0 else RED, zorder=3)
    ax.text(max(start, level) + 8, yy, f"{'+' if v > 0 else '−'}${abs(v)}", va="center", fontsize=12, color=INK)
for i in range(n - 1):  # connectors
    lv = 1914 + sum(v for _, v, k in wf[1:i + 1] if not k) if i > 0 else 1914
    ax.vlines(lv, n - 1 - i - 0.31, n - 2 - i + 0.31, color=GRAY, linewidth=0.8, linestyles=(0, (2, 2)))
ax.set_yticks(range(n)); ax.set_yticklabels([w[0] for w in wf][::-1], fontsize=12, color=INK)
ax.set_xlim(1300, 2230); ax.set_xticks([1400, 1600, 1800, 2000, 2200])
ax.set_xticklabels([f"${t:,}" for t in [1400, 1600, 1800, 2000, 2200]], fontsize=11)
ax.grid(axis="x", color=GRID, linewidth=0.9); ax.set_axisbelow(True)
fig.subplots_adjust(left=0.29, right=0.99, top=0.99, bottom=0.07)
save(fig, "waterfall.png")

# ---------- rent map ----------
pts = pd.read_parquet(os.path.join(HERE, "map_points.parquet"))
lon0, lon1, lat0, lat1 = -87.945, -87.52, 41.64, 42.03
p = pts[pts.longitude.between(lon0, lon1) & pts.latitude.between(lat0, lat1)]
cmap = LinearSegmentedColormap.from_list("rent", ["#23456B", "#2F6FA6", "#5DA9D6", "#A9D8F2", "#F4FAFE"])
fig = plt.figure(figsize=(5.0, 7.5), dpi=DPI)
fig.patch.set_facecolor(NAVY)
ax = fig.add_axes([0.06, 0.15, 0.9, 0.72]); ax.set_facecolor(NAVY)
hb = ax.hexbin(p.longitude, p.latitude, C=p.ppsf, reduce_C_function=np.median, gridsize=58, mincnt=8,
               cmap=cmap, vmin=1.2, vmax=3.6, linewidths=0.15, edgecolors=NAVY,
               extent=(lon0, lon1, lat0, lat1))
ax.set_xlim(lon0, lon1); ax.set_ylim(lat0, lat1); ax.set_aspect(1 / np.cos(np.radians(41.84))); ax.axis("off")
ax.plot(-87.72131, 41.68606, marker="*", ms=17, color=RED, mec="white", mew=1.2, zorder=5)
ax.text(-87.7125, 41.6715, "Midpointe", color="white", fontsize=11, fontweight="bold", ha="left", va="top")
ax.annotate("The Loop", xy=(-87.629, 41.881), xytext=(-87.575, 41.845), color="white", fontsize=11, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
ax.text(-87.565, 41.97, "Lake\nMichigan", color="#5F7FA6", fontsize=11, style="italic", ha="center")
fig.text(0.08, 0.955, "Where rent is highest", color="white", fontsize=17, fontweight="bold", family="Georgia", va="top")
fig.text(0.08, 0.915, "Median asking rent per sq ft, 2025–26 listings", color="#C9D3E3", fontsize=11, va="top")
cax = fig.add_axes([0.08, 0.085, 0.84, 0.018])
cb = fig.colorbar(hb, cax=cax, orientation="horizontal")
cb.outline.set_visible(False); cb.set_ticks([1.5, 2.0, 2.5, 3.0, 3.5])
cb.set_ticklabels(["$1.50", "$2.00", "$2.50", "$3.00", "$3.50+"]); cax.tick_params(colors="#C9D3E3", labelsize=10, length=0)
fig.text(0.08, 0.035, f"{len(p):,} listings, hexagons with 8 or more", color="#7F93AE", fontsize=9)
fig.savefig(os.path.join(OUT, "rent_map.png"), dpi=DPI, facecolor=NAVY)
plt.close(fig)


# ---------- photo backgrounds ----------
def overlay(src, dst, box_w, box_h, cx=0.5, cy=0.5, stops=((0, .92), (.45, .88), (.75, .45), (1, .25))):
    im = Image.open(os.path.join(PHOTOS, src)).convert("RGB")
    W, H = im.size; target = box_w / box_h
    if W / H > target:
        nw = int(H * target); x0 = int(min(max(cx * W - nw / 2, 0), W - nw)); im = im.crop((x0, 0, x0 + nw, H))
    else:
        nh = int(W / target); y0 = int(min(max(cy * H - nh / 2, 0), H - nh)); im = im.crop((0, y0, W, y0 + nh))
    im = im.resize((int(box_w * 200), int(box_h * 200)), Image.LANCZOS)
    if stops:
        w, h = im.size
        xs = np.linspace(0, 1, w)
        alpha = np.interp(xs, [s[0] for s in stops], [s[1] for s in stops])
        arr = np.asarray(im).astype(float)
        navy = np.array([0x16, 0x24, 0x3A], float)
        arr = arr * (1 - alpha[None, :, None]) + navy[None, None, :] * alpha[None, :, None]
        im = Image.fromarray(arr.clip(0, 255).astype("uint8"))
    im.save(os.path.join(OUT, dst), quality=88)


overlay("title_skyline.jpg", "bg_title.jpg", 13.333, 7.5, cy=0.52, stops=((0, .94), (.55, .9), (.8, .6), (1, .4)))
overlay("closing_skyline.jpg", "bg_close.jpg", 13.333, 7.5, cy=0.55, stops=((0, .92), (.55, .86), (.8, .6), (1, .45)))
overlay("greystone.jpg", "greystone_panel.jpg", 5.0, 7.5, cx=0.5, stops=None)
print("done", sorted(os.listdir(OUT)))
