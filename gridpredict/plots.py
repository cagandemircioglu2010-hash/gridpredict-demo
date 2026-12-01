"""Turkish-labelled figures built only from the saved files in ``outputs/``.

Because figures read the saved CSV/JSON (never the in-memory model), every
plotted number traces back to a file a reviewer can open.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

from . import config  # noqa: E402
from .textfmt import hhmm, iyelik_de, tr_date, tr_num  # noqa: E402

# ---- palette (validated: dataviz validate_palette.js, light mode) ----------
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e0"
SURFACE = "#ffffff"
BASE_LOAD = "#c9c8c2"
# The three methods the slides compare (RF, yesterday, 7-day median) take the
# first three slots, which pass every colour-vision check pairwise.
COLORS = {
    "random_forest": "#2a78d6",        # slot 1 blue
    "previous_day": "#eb6834",         # slot 2 orange
    "same_hour_median_7d": "#1baf7a",  # slot 3 aqua
    "same_hour_mean_7d": "#eda100",    # slot 4 yellow (always direct-labelled)
    "previous_week": "#e87ba4",        # slot 5 magenta (always direct-labelled or in a legend with line style)
    "random_forest_plus": "#6250d6",   # slot 7 violet
    "actual": INK,
}
GOOD, CRITICAL, NEUTRAL = "#0ca30c", "#d03b3b", "#b4b3ad"
LINESTYLE = {"random_forest": "-", "previous_day": "--", "previous_week": ":",
             "same_hour_median_7d": "-.", "same_hour_mean_7d": (0, (1, 1)), "random_forest_plus": (0, (5, 1))}
LABEL = config.METHOD_LABELS_TR

plt.rcParams.update({
    "font.family": "DejaVu Sans",       # full Turkish glyph coverage (ç ğ ı İ ö ş ü)
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})
COMMA = FuncFormatter(lambda v, _: tr_num(v, 1))
COMMA2 = FuncFormatter(lambda v, _: tr_num(v, 2))


def _load():
    out = config.OUTPUT_DIR
    pred = pd.read_csv(out / "predictions_test.csv", parse_dates=["timestamp"])
    daily = pd.read_csv(out / "daily_test.csv")
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    return pred, daily, m


def _hour_axis(ax):
    ax.set_xlim(-0.5, 23.5)
    ax.xaxis.set_major_locator(MultipleLocator(3))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.set_xticks(range(0, 24, 3), [hhmm(h) for h in range(0, 24, 3)])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Saat")
    ax.set_ylabel("Ortalama güç (kW)")
    ax.yaxis.set_major_formatter(COMMA)


def _save(fig, name):
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURE_DIR / name)
    plt.close(fig)


# ------------------------------------------------------------------ figures
def forecast_day(pred: pd.DataFrame, day: str, name="forecast_demo_day.png", show_baselines=True,
                 figsize=(10, 5)):
    d = pred[pred["date"] == day].sort_values("hour")
    hours = d["hour"].to_numpy()
    fig, ax = plt.subplots(figsize=figsize)
    ax.axvspan(9.5, 17.5, color="#f3f2ee", zorder=0, lw=0)
    ax.text(13.5, 0.02, "Makine penceresi 10.00–18.00", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.fill_between(hours, d["pi_low_kw"], d["pi_high_kw"], color=COLORS["random_forest"],
                    alpha=0.12, lw=0, label="RF hata bandı (%80 hedef)")
    methods = ["previous_day", "same_hour_median_7d", "random_forest"] if show_baselines else ["random_forest"]
    for m in methods:
        ax.plot(hours, d[f"pred_{m}"], LINESTYLE[m], color=COLORS[m], lw=2, label=f"Tahmin: {LABEL[m]}")
    ax.plot(hours, d["target_kw"], "-o", color=INK, lw=2, ms=4, label="Gerçek ölçüm (sonradan)")
    rf_peak = int(d["pred_random_forest"].to_numpy().argmax())
    act_peak = int(d["target_kw"].to_numpy().argmax())
    ax.annotate(f"Tahmini tepe {hhmm(rf_peak)}", (rf_peak, d["pred_random_forest"].iloc[rf_peak]),
                xytext=(-14, 0), textcoords="offset points", ha="right", va="center", fontsize=9,
                color=COLORS["random_forest"], fontweight="bold")
    ax.annotate(f"Gerçek tepe {hhmm(act_peak)}", (act_peak, d["target_kw"].iloc[act_peak]),
                xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9, color=INK,
                fontweight="bold")
    _hour_axis(ax)
    ax.set_ylim(bottom=0)
    mae = np.mean(np.abs(d["target_kw"] - d["pred_random_forest"]))
    ax.set_title(f"{tr_date(day)}: gece 00.00'da verilen 24 saatlik tahmin", pad=26)
    ax.text(0, 1.02, f"Random Forest bu gün için MAE = {tr_num(mae, 3)} kW",
            transform=ax.transAxes, fontsize=10, color=INK_2, va="bottom")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9, ncol=3)
    _save(fig, name)


def schedule_day(pred: pd.DataFrame, daily: pd.DataFrame, day: str, name="schedule_demo_day.png"):
    d = pred[pred["date"] == day].sort_values("hour")
    row = daily[(daily["date"] == day) & (daily["method"] == "random_forest")].iloc[0]
    sc = config.DEFAULT_SCENARIO
    actual = d["target_kw"].to_numpy()
    starts = [("Yayımlanan kuralın önerisi", int(row["recommended_start"]), COLORS["random_forest"]),
              ("Her zamanki", sc.fixed_start, COLORS["previous_day"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    ymax = max(actual.max() + sc.power_kw, 0.1) * 1.18
    for ax, (label, start, color) in zip(axes, starts, strict=True):
        app = np.zeros(24)
        app[start:start + sc.duration_h] = sc.power_kw
        ax.bar(range(24), actual, color=BASE_LOAD, width=0.85, label="Ölçülen ev yükü")
        ax.bar(range(24), app, bottom=actual, color=color, width=0.85,
               label=f"Cihaz {tr_num(sc.power_kw, 0)} kW × {sc.duration_h} saat")
        peak = float((actual + app).max())
        ax.axhline(peak, color=INK, lw=1, ls="--")
        ax.text(23.4, peak, f"tepe {tr_num(peak, 2)} kW", ha="right", va="bottom", fontsize=9, color=INK)
        ax.axvspan(9.5, 17.5, color="#f3f2ee", zorder=0, lw=0)
        _hour_axis(ax)
        ax.set_ylim(0, ymax)
        ax.set_title(f"{label} başlangıç: {hhmm(start)}")
        ax.legend(loc="upper left", fontsize=9)
    axes[1].set_ylabel("")
    imp = row["improvement_kw"]
    verdict = {"improved": "öneri tepeyi düşürdü", "worsened": "öneri tepeyi yükseltti",
               "unchanged": "iki plan aynı tepeyi verdi"}[row["outcome"]]
    fig.suptitle(f"{tr_date(day)} — simülasyon: aynı 2 kWh, farklı saat → fark "
                 f"{tr_num(imp, 3)} kW ({verdict})", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    _save(fig, name)


def schedule_summary(m: dict, name="schedule_summary.png", figsize=(12, 4.2)):
    rows = [("previous_week", m["scheduling"]["previous_week"]),
            ("previous_day", m["scheduling"]["previous_day"]),
            ("random_forest", m["scheduling"]["random_forest"])]
    oracle = m["decision_rules"]["test"]["oracle"]
    labels = [f"Tahmin: {LABEL[k]}" for k, _ in rows] + ["Gerçeği bilen kural (üst sınır)"]
    improved = [s["days_improved"] for _, s in rows] + [oracle["days_improved"]]
    same = [s["days_unchanged"] for _, s in rows] + [oracle["days_unchanged"]]
    worse = [s["days_worsened"] for _, s in rows] + [oracle["days_worsened"]]
    n = rows[0][1]["n_days"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.35, 1]})
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for vals, color, lab in ((improved, GOOD, "İyileşti"), (same, NEUTRAL, "Değişmedi"),
                             (worse, CRITICAL, "Kötüleşti")):
        bars = ax1.barh(y, vals, left=left, color=color, height=0.6, label=lab,
                        edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, vals, strict=True):
            if v >= 12:
                ax1.text(b.get_x() + b.get_width() / 2, b.get_y() + b.get_height() / 2, str(v),
                         ha="center", va="center", fontsize=9, color="white" if color != NEUTRAL else INK)
        left += np.array(vals)
    ax1.set_yticks(y, labels)
    ax1.set_xlim(0, n)
    ax1.set_xlabel(f"Gün sayısı (toplam {n} tam test günü)")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9)
    ax1.set_title("Yayımlanan kural: her zamanki 16.00'ya göre gün sonuçları", pad=26)

    means = [s["mean_improvement_kw"] for _, s in rows] + [oracle["mean_improvement_kw"]]
    boot = m["bootstrap"]["mean_schedule_improvement_random_forest_kw"]
    colors = [COLORS[k] for k, _ in rows] + [INK]
    ax2.axvline(0, color=INK_2, lw=1)
    ax2.scatter(means, y, color=colors, s=60, zorder=3)
    rf_i = 2
    ax2.errorbar([means[rf_i]], [rf_i], xerr=[[means[rf_i] - boot["ci95_low"]], [boot["ci95_high"] - means[rf_i]]],
                 color=COLORS["random_forest"], capsize=4, lw=1.5)
    ob = oracle["bootstrap"]
    ax2.errorbar([means[3]], [3], xerr=[[means[3] - ob["ci95_low"]], [ob["ci95_high"] - means[3]]],
                 color=INK, capsize=4, lw=1.5)
    for xi, yi in zip(means, y, strict=True):
        ax2.text(xi, yi + 0.28, f"{tr_num(xi, 3)}", ha="center", fontsize=9, color=INK)
    ax2.set_yticks(y, [""] * len(y))
    ax2.set_ylim(-0.6, len(labels) - 0.4)
    ax1.set_ylim(-0.6, len(labels) - 0.4)
    ax2.xaxis.set_major_formatter(COMMA2)
    ax2.set_xlabel("Ortalama tepe düşüşü (kW), %95 güven aralığı")
    ax2.grid(axis="y", visible=False)
    ax2.set_title("Pozitif = öneri tepeyi düşürdü", pad=26)
    fig.tight_layout()
    _save(fig, name)


def example_week(name="example_week.png", figsize=(11, 3.8)):
    w = pd.read_csv(config.OUTPUT_DIR / "example_week.csv", parse_dates=["timestamp"])
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(w["timestamp"], w["target_kw"], color=COLORS["random_forest"], lw=1.6)
    ax.fill_between(w["timestamp"], 0, w["target_kw"], color=COLORS["random_forest"], alpha=0.08, lw=0)
    days = pd.to_datetime(w["date"].unique())
    for d in days:
        ax.axvline(d, color=GRID, lw=1, zorder=0)
        ax.text(d + pd.Timedelta(hours=12), 1.0, tr_date(str(d.date()), short=True),
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9, color=INK_2)
    ax.set_xticks([d + pd.Timedelta(hours=h) for d in days for h in (0, 12)],
                  [("00" if i % 2 == 0 else "12") for i in range(2 * len(days))], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(w["timestamp"].min(), w["timestamp"].max())
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Ortalama güç (kW)")
    ax.set_xlabel("Saat (her gün 00 ve 12)")
    ax.yaxis.set_major_formatter(COMMA)
    first, last = str(days.min().date()), str(days.max().date())
    ax.set_title(f"Gerçek bir hafta: {tr_date(first, weekday=False)} – {tr_date(last, weekday=False)}", pad=22)
    n_missing = int(w["target_kw"].isna().sum())
    if n_missing:
        ax.text(1.0, -0.22, f"Çizgideki boşluk: 60 dakikası tam olmayan {n_missing} geçersiz saat",
                transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
    _save(fig, name)


def mae_by_hour(name="mae_by_hour.png"):
    e = pd.read_csv(config.OUTPUT_DIR / "error_by_hour.csv")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for mth in ["previous_day", "same_hour_median_7d", "random_forest"]:
        ax.plot(e["hour"], e[mth], linestyle=LINESTYLE[mth], color=COLORS[mth], lw=2, marker="o", ms=3,
                label=LABEL[mth])
    _hour_axis(ax)
    ax.set_ylabel("Ortalama mutlak hata (kW)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Hata günün hangi saatinde büyüyor? (test dönemi, saat başına MAE)")
    _save(fig, name)


def test_metrics(m: dict, name="test_metrics.png"):
    methods = ["previous_week", "previous_day", "same_hour_mean_7d", "same_hour_median_7d", "random_forest"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, fmt, xlabel in (
        (ax1, "mae_kw", 3, "Saatlik MAE (kW) — düşük daha iyi"),
        (ax2, "peak_hour_hit_rate_pct", 1, "Tepe saati ±1 saat isabeti (%) — yüksek daha iyi"),
    ):
        vals = [m["forecast"][k][key] for k in methods]
        bars = ax.barh(range(len(methods)), vals, color=[COLORS[k] for k in methods], height=0.55)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  {tr_num(v, fmt)}",
                    va="center", fontsize=10, color=INK)
        ax.set_yticks(range(len(methods)), [LABEL[k] for k in methods])
        ax.set_xlim(0, max(vals) * 1.25)
        ax.xaxis.set_major_formatter(COMMA if key == "mae_kw" else FuncFormatter(lambda v, _: f"{v:.0f}"))
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    ax2.set_yticks(range(len(methods)), [""] * len(methods))
    n_days = m["forecast"]["random_forest"]["peak_hour_days"]
    fig.suptitle(f"Test dönemi {tr_date(m['test_period']['first_date'])} – {tr_date(m['test_period']['last_date'])}: "
                 f"{m['coverage']['eligible_test_hours']} saat, {n_days} tam gün", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    _save(fig, name)


def peak_flattening(name="peak_flattening.png"):
    daily = pd.read_csv(config.OUTPUT_DIR / "daily_test.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    lim = daily["actual_peak_kw"].max() * 1.05
    for ax, mth in zip(axes, ["previous_day", "random_forest"], strict=True):
        g = daily[daily["method"] == mth]
        ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls="--")
        ax.scatter(g["actual_peak_kw"], g["predicted_peak_kw"], s=14, color=COLORS[mth], alpha=0.7,
                   edgecolor=SURFACE, linewidth=0.5)
        bias = (g["predicted_peak_kw"] - g["actual_peak_kw"]).mean()
        ax.set_title(f"{LABEL[mth]}: ort. tepe sapması {tr_num(bias, 2)} kW")
        ax.set_xlabel("Gerçek günlük tepe (kW)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)
        ax.text(lim * 0.97, lim * 0.05, "çizginin altı = tepeyi\nolduğundan düşük tahmin",
                ha="right", va="bottom", fontsize=8, color=MUTED)
    axes[0].set_ylabel("Tahmin edilen günlük tepe (kW)")
    fig.tight_layout()
    _save(fig, name)


def data_coverage(name="data_coverage.png"):
    c = pd.read_csv(config.OUTPUT_DIR / "monthly_coverage.csv")
    splits = json.loads((config.OUTPUT_DIR / "splits.json").read_text())
    fig, ax = plt.subplots(figsize=(11, 3.2))
    x = np.arange(len(c))
    month_start = pd.to_datetime(c.iloc[:, 0])
    split_of = np.where(month_start <= pd.Timestamp(splits["train"]["last_date"]), "train",
                        np.where(month_start <= pd.Timestamp(splits["validation"]["last_date"]),
                                 "validation", "test"))
    color = {"train": "#9ec5f4", "validation": "#3987e5", "test": "#184f95"}
    ax.bar(x, 100 * c["valid_share"], color=[color[s] for s in split_of], width=0.8)
    ticks = [i for i, d in enumerate(month_start) if d.month == 1]
    ax.set_xticks(ticks, [str(month_start[i].year) for i in ticks])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Geçerli saat (%)")
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    handles = [Patch(color=color[s], label=lab) for s, lab in
               (("train", "Eğitim"), ("validation", "Doğrulama"), ("test", "Test"))]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9)
    ax.set_title("Ay başına geçerli (60/60 dakika) saat oranı ve kronolojik bölme", pad=24)
    _save(fig, name)


def feature_importance(name="feature_importance.png"):
    f = pd.read_csv(config.OUTPUT_DIR / "feature_importance.csv").iloc[::-1]
    names = {"mean_same_hour_7d": "Son 7 gün aynı saat ort.", "hour": "Saat", "day_of_week": "Haftanın günü",
             "lag_168h": "168 saat önce (geçen hafta)", "lag_24h": "24 saat önce (dün)", "month": "Ay"}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(range(len(f)), f["permutation_mae_increase_kw"], xerr=f["permutation_std_kw"],
            color=COLORS["random_forest"], height=0.55, capsize=3, ecolor=INK_2)
    ax.set_yticks(range(len(f)), [names.get(n, n) for n in f["feature"]])
    ax.xaxis.set_major_formatter(COMMA2)
    ax.set_xlabel("Karıştırıldığında MAE artışı (kW, doğrulama dönemi)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Random Forest en çok hangi bilgiye dayanıyor?")
    _save(fig, name)


def average_profile(name="average_profile.png", figsize=(7, 3.4)):
    prof = pd.read_csv(config.OUTPUT_DIR / "hourly_profile.csv")
    fig, ax = plt.subplots(figsize=figsize)
    ax.axvspan(9.5, 17.5, color="#f3f2ee", zorder=0, lw=0)
    ax.text(13.5, 0.03, "Makine penceresi", transform=ax.get_xaxis_transform(), ha="center",
            fontsize=9, color=MUTED)
    ax.plot(prof["hour"], prof["weekday_kw"], color=COLORS["random_forest"], lw=2.2, label="Hafta içi")
    ax.plot(prof["hour"], prof["weekend_kw"], "--", color=COLORS["previous_day"], lw=2.2, label="Hafta sonu")
    peak_h = int(prof["weekday_kw"].idxmax())
    ax.annotate("akşam tepesi", (prof["hour"][peak_h], prof["weekday_kw"][peak_h]), xytext=(19.2, 0.75),
                textcoords="data", fontsize=9, color=INK, ha="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    _hour_axis(ax)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Ortalama günlük yük profili (2006–2010, tüm geçerli saatler)", fontsize=11)
    _save(fig, name)


def walk_forward(name="walk_forward.png", figsize=(11, 6.6)):
    wf = pd.read_csv(config.OUTPUT_DIR / "walk_forward.csv")
    x = np.arange(len(wf))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
    for mth in ["previous_day", "previous_week", "random_forest"]:
        ax1.plot(x, wf[f"mae_{mth}"], linestyle=LINESTYLE[mth], color=COLORS[mth], lw=2, marker="o", ms=4,
                 label=LABEL[mth])
    ax1.set_ylabel("Saatlik MAE (kW)")
    ax1.set_ylim(bottom=0)
    ax1.yaxis.set_major_formatter(COMMA)
    ax1.legend(loc="lower left", ncol=3, fontsize=9)
    wins = int((wf["mae_random_forest"] < wf["mae_previous_day"]).sum())
    ax1.set_title(f"Tahmin: Random Forest {len(wf)} çeyreğin {iyelik_de(wins)} dünün aynı saatinden daha az hatalı", pad=10)
    colors = [GOOD if v > config.TIE_TOLERANCE_KW else CRITICAL for v in wf["sched_random_forest"]]
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax2.bar(x, wf["sched_random_forest"], color=colors, width=0.6)
    ax2.scatter(x, wf["sched_oracle"], color=INK, marker="_", s=260, lw=2, zorder=3)
    ax2.axhline(0, color=INK_2, lw=1)
    ax2.set_ylabel("Ort. tepe düşüşü (kW)")
    ax2.yaxis.set_major_formatter(COMMA2)
    ax2.legend(handles=[Patch(color=GOOD, label="RF önerisi daha iyi"), Patch(color=CRITICAL, label="RF önerisi daha kötü"),
                        Line2D([], [], color=INK, lw=2, label="Gerçeği bilen kural (üst sınır)")],
               loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9, ncol=3)
    pos = int((wf["sched_random_forest"] > config.TIE_TOLERANCE_KW).sum())
    ax2.set_title(f"Planlama (yayımlanan kural, her zamanki 16.00'ya göre): yalnızca {pos}/{len(wf)} çeyrekte kazanç",
                  pad=10)
    ax2.set_xticks(x, wf["quarter"], rotation=0, fontsize=9)
    ax2.grid(axis="x", visible=False)
    ax1.grid(axis="x", visible=False)
    fig.suptitle("Çeyreklik geriye dönük test (sabit derinlik 8): her çeyrek, öncesindeki tüm veriyle yeniden "
                 "eğitildi.\nDerinlik, bazı erken çeyreklerden sonraki doğrulama döneminde seçildi; gerçek zamanlı "
                 "bir deneme değil.", x=0.01, ha="left", fontsize=10, color=INK_2)
    fig.tight_layout()
    _save(fig, name)


def window_comparison(name="window_comparison.png", figsize=(9.4, 4.2)):
    s = pd.read_csv(config.OUTPUT_DIR / "sensitivity.csv")
    m = json.loads((config.OUTPUT_DIR / "metrics.json").read_text(encoding="utf-8"))
    et = m["evening_timer_exploratory"]["1.0"]
    timer = et["timer_start"]
    rows = [("10-18", "Öğleden sonra 10–18\nkıyas: her zamanki 16.00"),
            ("18-24", "Akşam 18–24\nkıyas: her zamanki 18.00"),
            ("timer", f"Akşam 18–24\nkıyas: zamanlayıcı {hhmm(timer)}\n(doğrulamada seçildi)")]
    fig, ax = plt.subplots(figsize=figsize)
    yt, yl = [], []
    for y, (window, label) in enumerate(rows):
        if window == "timer":
            r = et["published"]["vs_timer"]
            pts = [("random_forest", 0.0, r["mean_improvement_kw"], r["ci95_low_kw"], r["ci95_high_kw"])]
        else:
            pts = []
            for mth, dy in (("random_forest", 0.18), ("previous_day", -0.18)):
                r = s[(s["window"] == window) & (s["power_kw"] == 1.0) & (s["duration_h"] == 2)
                      & (s["method"] == mth)].iloc[0]
                pts.append((mth, dy, r["mean_improvement_kw"], r["ci95_low_kw"], r["ci95_high_kw"]))
            ax.scatter([r["oracle_mean_improvement_kw"]], [y], marker="D", color=INK, s=36, zorder=3,
                       label="Gerçeği bilen kural (üst sınır)" if y == 0 else None)
        for mth, dy, mean, lo, hi in pts:
            ax.errorbar([mean], [y + dy], xerr=[[mean - lo], [hi - mean]], fmt="o", color=COLORS[mth], capsize=4,
                        lw=1.8, ms=7, label=LABEL[mth] if y == 0 else None)
            ax.text(hi + 0.008, y + dy, tr_num(mean, 3), va="center", fontsize=9, color=INK)
        yt.append(y)
        yl.append(label)
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(yt, yl)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.xaxis.set_major_formatter(COMMA2)
    ax.set_xlabel("Ortalama tepe düşüşü (kW), %95 güven aralığı\n1 kW × 2 saat makine · yayımlanan kural")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=9)
    ax.set_title("Akşam: her zamanki 18.00'i geçiyor, zamanlayıcıyı net geçemiyor (keşif)", fontsize=12)
    _save(fig, name)


def opportunity_breakdown(m: dict, name="opportunity_breakdown.png", figsize=(10, 4.2)):
    """How often a different start could have helped, and what each rule did (counts, not shares)."""
    pub = m["scheduling"]["random_forest"]["published_breakdown"]
    hh = m["scheduling"]["random_forest"]["household_breakdown"]
    rows = [
        (f"Fırsat olan günler ({pub['opportunity_days']})", pub["on_opportunity_days"]),
        (f"Fırsat olmayan günler ({pub['no_opportunity_days']})", pub["on_no_opportunity_days"]),
        (f"Hane kuralının saat\ndeğişikliği istediği günler ({hh['moved_days']})", hh["when_moved"]),
    ]
    fig, ax = plt.subplots(figsize=figsize)
    y = np.array([0, 1, 2.45])
    for yi, (_label, c) in zip(y, rows, strict=True):
        left = 0
        for key, color, lab in (("improved", GOOD, "Tepe düştü"), ("unchanged", NEUTRAL, "Fark yok"),
                                ("worsened", CRITICAL, "Tepe yükseldi")):
            v = c[key]
            ax.barh(yi, v, left=left, color=color, height=0.62, edgecolor=SURFACE, linewidth=2,
                    label=lab if yi == 0 else None)
            if v:
                ax.text(left + v / 2, yi, str(v), ha="center", va="center", fontsize=12, fontweight="bold",
                        color=INK if color == NEUTRAL else "white")
            left += v
    ax.set_yticks(y, [r[0] for r in rows], fontsize=11)
    ax.set_ylim(3.0, -0.75)
    ax.set_xlim(0, max(pub["no_opportunity_days"], hh["moved_days"]) * 1.02)
    ax.set_xlabel(f"Gün sayısı · {pub['n_days']} puanlanabilen test günü · 1 kW × 2 saat, her zamanki saat 16.00")
    ax.grid(axis="y", visible=False)
    ax.axhline(1.72, color=GRID, lw=1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=10)
    ax.set_title("Üstteki iki çubuk: yayımlanan kural · alttaki: hane kuralı (eşitlikte saati korur)", pad=30,
                 fontsize=11, color=INK_2, fontweight="normal")
    _save(fig, name)


def demo_story(pred: pd.DataFrame, daily: pd.DataFrame, day: str, name="demo_story.png", figsize=(11.5, 4.6)):
    """The demo day in two moments: what is known at midnight, and what the day revealed."""
    d = pred[pred["date"] == day].sort_values("hour")
    sc = config.DEFAULT_SCENARIO
    usual = sc.fixed_start
    row = daily[(daily["date"] == day) & (daily["method"] == "random_forest")].iloc[0]
    moved = int(row["recommended_start"])        # the published rule's choice
    hours = np.arange(24)
    fc, act = d["pred_random_forest"].to_numpy(), d["target_kw"].to_numpy()

    def block(start):
        b = np.zeros(24)
        b[start:start + sc.duration_h] = sc.power_kw
        return b

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    ymax = max((act + block(moved)).max(), (fc + block(usual)).max()) * 1.22
    for ax in (ax1, ax2):
        ax.axvspan(sc.window_start - 0.5, sc.window_end - 0.5, color="#f3f2ee", zorder=0, lw=0)
    # midnight
    ax1.bar(hours, fc, color="#bcd6f5", width=0.85, label="Tahmin edilen ev yükü")
    ax1.bar(hours, block(usual), bottom=fc, color=COLORS["random_forest"], width=0.85,
            label=f"Makine {hhmm(usual)}'da (tavsiye)")
    p_usual, p_moved = float((fc + block(usual)).max()), float((fc + block(moved)).max())
    ax1.axhline(p_usual, color=INK, lw=1, ls="--")
    ax1.text(-0.3, p_usual, f"tahmini günlük tepe {tr_num(p_usual, 2)} kW\n({hhmm(moved)} ile de aynı: "
             f"{tr_num(p_moved, 2)} kW)", va="bottom", fontsize=9, color=INK)
    ax1.set_title("Gece 00.00: bilinen yalnızca tahmin", loc="left")
    # revealed
    ax2.bar(hours, act, color=BASE_LOAD, width=0.85, label="Ölçülen ev yükü")
    ax2.bar(hours, block(usual), bottom=act, color=COLORS["random_forest"], width=0.85,
            label=f"Makine {hhmm(usual)}'da")
    alt_block = block(moved)
    on = alt_block > 0
    ax2.bar(hours[on], alt_block[on], bottom=act[on], color="none", edgecolor=COLORS["previous_day"], hatch="///",
            width=0.85, linewidth=1.2, label=f"{hhmm(moved)}'e kaysaydı")
    r_usual, r_moved = float((act + block(usual)).max()), float((act + alt_block).max())
    ax2.axhline(r_usual, color=COLORS["random_forest"], lw=1, ls="--")
    ax2.axhline(r_moved, color=COLORS["previous_day"], lw=1, ls="--")
    ax2.text(23.4, r_usual + 0.03, f"{hhmm(usual)}: {tr_num(r_usual, 2)} kW", ha="right", va="bottom", fontsize=9,
             color=INK)
    ax2.text(23.4, r_moved, f"{hhmm(moved)}: {tr_num(r_moved, 2)} kW (+{tr_num(r_moved - r_usual, 2)})",
             ha="right", va="bottom", fontsize=9, color=INK)
    ax2.set_title("Gün bitince: gerçek ölçüm ortaya çıktı", loc="left")
    for ax in (ax1, ax2):
        _hour_axis(ax)
        ax.set_ylim(0, ymax)
        ax.legend(loc="upper left", fontsize=8.5)
    ax2.set_ylabel("")
    fig.suptitle(f"{tr_date(day)} · makine 1 kW × 2 saat, {hhmm(sc.window_start)}–{hhmm(sc.window_end)} arasında "
                 "bitmeli", x=0.01, ha="left", fontsize=11, color=INK_2)
    fig.tight_layout()
    _save(fig, name)


def external_validation(name="external_validation.png", figsize=(12, 4.6), suptitle=True):
    """Six German homes: forecast error per home, and what each plan does to energy and to the home's peak."""
    path = config.OUTPUT_DIR / "external_validation.json"
    if not path.exists():
        return
    ext = json.loads(path.read_text(encoding="utf-8"))
    hh = ext["households"]
    pooled = ext["pooled_household_days"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    homes = [str(i) for i in range(1, 7)]
    y = np.arange(len(homes))
    ax1.barh(y + 0.19, [hh[h]["yesterday_mae_kw"] for h in homes], 0.36, color=COLORS["previous_day"],
             label="Dünün aynı saati")
    ax1.barh(y - 0.19, [hh[h]["median_mae_kw"] for h in homes], 0.36, color=COLORS["same_hour_median_7d"],
             label="7 günlük medyan")
    for yi, h in zip(y, homes, strict=True):
        ax1.text(hh[h]["median_mae_kw"] + 0.004, yi - 0.19, tr_num(hh[h]["median_mae_kw"], 3), va="center", fontsize=8.5,
                 color=INK)
    ax1.set_yticks(y, [f"Ev {h} · {hh[h]['days']} gün" for h in homes])
    ax1.invert_yaxis()
    ax1.xaxis.set_major_formatter(COMMA2)
    ax1.set_xlabel("Saatlik MAE (kW)")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.set_title("Tahmin: medyan 6/6 evde daha isabetli", fontsize=11.5)
    plans = [("timer", "Sabit 22.00", "#9aa8b8"), ("peak", "Yalnız ev\ntepesi", COLORS["same_hour_median_7d"]),
             ("flexibility", "GridPredict\nesneklik", COLORS["random_forest"])]
    agg = ext.get("aggregate")
    panels = [(ax2, [pooled[k]["shifted_kwh"] for k, _, _ in plans], "Puant (17–22) dışına taşınan\ncihaz enerjisi (kWh)",
               lambda v: f"{v:,.0f}".replace(",", "."))]
    if agg:
        panels.append((ax3, [agg["plans"][k]["mean_peak_kw"] for k, _, _ in plans],
                       "Evlerin toplam yükü: günlük\ntepe, ortalama (kW)", lambda v: tr_num(v, 2)))
    else:
        panels.append((ax3, [pooled[k]["days_worsened"] for k, _, _ in plans], "Ev tepesinin yükseldiği\ngün sayısı",
                       lambda v: f"{v:,.0f}".replace(",", ".")))
    for ax, vals, label, fmt in panels:
        bars = ax.bar(range(3), vals, color=[c for _, _, c in plans], width=0.62)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02, fmt(v), ha="center", va="bottom",
                    fontsize=10, color=INK, fontweight="bold")
        ax.set_xticks(range(3), [lab for _, lab, _ in plans], fontsize=9)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
        ax.grid(axis="x", visible=False)
        ax.set_title(label, fontsize=11.5)
    if suptitle:
        days = f"{pooled['days']:,}".replace(",", ".")
        fig.suptitle(f"Almanya, 6 konut sayacı, 2017 · {days} hane-günü · kural hiç ayarlanmadı · "
                     "1 kW × 2 saat cihaz simülasyonu", x=0.01, ha="left", fontsize=10.5, color=INK_2)
    fig.tight_layout()
    _save(fig, name)


def aggregate_profile(name="aggregate_profile.png", figsize=(10, 4.4), title=True):
    """Six German homes added together: a synchronized 22.00 timer builds a new evening peak."""
    path = config.OUTPUT_DIR / "external_validation.json"
    if not path.exists() or "aggregate" not in json.loads(path.read_text(encoding="utf-8")):
        return
    agg = json.loads(path.read_text(encoding="utf-8"))["aggregate"]
    fig, ax = plt.subplots(figsize=figsize)
    ax.axvspan(16.5, 21.5, color=COLORS["previous_day"], alpha=0.08, lw=0)
    ax.text(19, 0.97, "puant 17.00–22.00", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9,
            color=COLORS["previous_day"])
    lines = [("usual", "Her zamanki 18.00", "#c4cbd4", "--"), ("timer", "Sabit 22.00", "#7d8b9c", "-"),
             ("flexibility", "GridPredict esneklik", COLORS["random_forest"], "-")]
    for key, label, color, ls in lines:
        prof = agg["plans"][key]["mean_profile_kw"]
        ax.plot(range(24), prof, color=color, lw=2.4, ls=ls, label=label)
    tp = agg["plans"]["timer"]["mean_profile_kw"]
    h = int(np.argmax(tp))
    ax.annotate("zamanlayıcı tüm evleri\naynı saate topluyor", xy=(h, tp[h]), xytext=(h - 7.2, tp[h] + 0.15), fontsize=9.5,
                color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    _hour_axis(ax)
    ax.set_ylabel("Toplam yük (kW, ortalama gün)")
    ax.yaxis.set_major_formatter(COMMA2)
    ax.set_ylim(0, max(tp) * 1.25)
    ax.legend(loc="upper left", fontsize=9)
    if title:
        ax.set_title(f"Almanya, 2017 · her gün ölçümü olan evlerin toplamı (ortalama {tr_num(agg['mean_homes'], 1)} ev, "
                     f"{agg['days']} gün)", fontsize=11.5)
    fig.text(0.01, -0.03, "Her evde aynı 1 kW × 2 saat cihaz; yükler toplandı. Gerçek bir dağıtım hattı değil, küçük bir ev "
             "grubu. Bu ölçüt, ev başına sonuçlar görüldükten sonra eklendi; kural değiştirilmedi.",
             fontsize=8, color=MUTED)
    _save(fig, name)


def feeder_lcl(name="feeder_lcl.png", figsize=(11, 4.2), title=True):
    """London, 10 feeders of 100 real homes: summed load per plan and what each plan moves out of the puant."""
    path = config.OUTPUT_DIR / "feeder_lcl.json"
    if not path.exists():
        return
    lc = json.loads(path.read_text(encoding="utf-8"))
    pl, prof = lc["plans"], lc["mean_feeder_profile_kw"]
    plans = [("usual", "Her zamanki 18.00", "#c4cbd4", "--"), ("timer", "Sabit 22.00 zamanlayıcı", "#7d8b9c", "-"),
             ("random_all", "Rastgele saat (18–22)", COLORS["same_hour_mean_7d"], ":"),
             ("flexibility", "GridPredict", COLORS["random_forest"], "-")]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize, gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax1.axvspan(16.5, 21.5, color=COLORS["previous_day"], alpha=0.08, lw=0)
    ax1.text(19, 0.03, "puant 17–22", transform=ax1.get_xaxis_transform(), ha="center", va="bottom", fontsize=9,
             color=COLORS["previous_day"])
    for key, label, color, ls in plans:
        ax1.plot(range(24), prof[key], color=color, lw=2.3, ls=ls, label=label)
    _hour_axis(ax1)
    ax1.set_xlim(12, 23.5)
    ax1.set_ylabel("100 evin toplam yükü (kW, ortalama gün)")
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.set_title("Ortalama akşam", fontsize=11.5)
    for ax, key, lab, fmt in ((ax2, "mean_feeder_peak_kw", "Günlük tepe, ortalama (kW)", lambda v: tr_num(v, 0)),
                              (ax3, "mean_shifted_kwh_per_feeder_day", "Puanttan kayan enerji\n(kWh/gün)",
                               lambda v: tr_num(v, 0))):
        vals = [pl[k][key] for k, _, _, _ in plans]
        bars = ax.bar(range(4), vals, color=[c for _, _, c, _ in plans], width=0.66)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02, fmt(v), ha="center", va="bottom", fontsize=10,
                    fontweight="bold", color=INK)
        ax.set_xticks(range(4), ["Her\nzamanki", "Sabit\n22.00", "Rastgele", "Grid-\nPredict"], fontsize=9)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        ax.grid(axis="x", visible=False)
        ax.set_title(lab, fontsize=11.5)
    if title:
        fd = round(lc['feeder_days'] / lc['feeders'])
        fig.suptitle(f"Londra, 2013 · {lc['feeders']} grup × {lc['homes_per_feeder']} gerçek ev · her grup ~{fd} gün · "
                     "her evde 1 kW × 2 saat cihaz, haftada ~4 gün", x=0.01, ha="left", fontsize=10.5, color=INK_2)
    fig.text(0.01, -0.04, "Veri: Low Carbon London akıllı sayaçları (UK Power Networks; Tindemans 2023, 4TU, CC BY 4.0). "
             "Protokol çalıştırılmadan önce yazıldı (gridpredict/feeder_lcl.py). Grup = 100 ev, haritalanmış bir hat değil.",
             fontsize=8, color=MUTED)
    fig.tight_layout()
    _save(fig, name)


def feeder_coord(name="feeder_coord.png", figsize=(11, 4.2), title=True):
    """Holdout: 1,000 new London homes; the coordinated rule against every other plan."""
    path = config.OUTPUT_DIR / "feeder_coord.json"
    if not path.exists():
        return
    co = json.loads(path.read_text(encoding="utf-8"))
    pl = co["plans"]
    plans = [("usual", "Her zamanki 18.00", "#c4cbd4", "--"), ("timer", "Sabit 22.00", "#7d8b9c", "-"),
             ("random_all", "Rastgele saat", COLORS["same_hour_mean_7d"], ":"),
             ("coordinated", "GridPredict (koordineli)", COLORS["random_forest"], "-")]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize, gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax1.axvspan(16.5, 21.5, color=COLORS["previous_day"], alpha=0.08, lw=0)
    ax1.text(19, 0.03, "puant 17–22", transform=ax1.get_xaxis_transform(), ha="center", va="bottom", fontsize=9,
             color=COLORS["previous_day"])
    for key, label, color, ls in plans:
        ax1.plot(range(24), pl[key]["mean_group_profile_kw"], color=color, lw=2.3, ls=ls, label=label)
    _hour_axis(ax1)
    ax1.set_xlim(12, 23.5)
    ax1.set_ylabel("100 evin toplam yükü (kW, ortalama gün)")
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.set_title("Ortalama akşam", fontsize=11.5)
    for ax, key, lab in ((ax2, "mean_group_peak_kw", "Günlük tepe, ortalama (kW)"),
                         (ax3, "mean_shifted_kwh_per_group_day", "Puanttan kayan enerji\n(kWh/gün)")):
        vals = [pl[k][key] for k, _, _, _ in plans]
        bars = ax.bar(range(4), vals, color=[c for _, _, c, _ in plans], width=0.66)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02, tr_num(v, 1 if key == "mean_group_peak_kw" else 0), ha="center",
                    va="bottom", fontsize=10, fontweight="bold", color=INK)
        ax.set_xticks(range(4), ["Her\nzamanki", "Sabit\n22.00", "Rastgele", "Grid-\nPredict"], fontsize=9)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        ax.grid(axis="x", visible=False)
        ax.set_title(lab, fontsize=11.5)
    if title:
        gd = round(co['group_days'] / 10)
        fig.suptitle(f"Londra, 2013 · yeni 1.000 ev (önceki testte kullanılmadı) · 10 grup × 100 ev · her grup ~{gd} gün · "
                     "protokol önceden yazıldı", x=0.01, ha="left", fontsize=10.5, color=INK_2)
    fig.text(0.01, -0.04, "Koordineli öneri: her ev yalnızca kendi tahmini en yüksek saatlik tüketimini artırmayan saatler "
             "arasından; evler, "
             "grubun tahmini toplam tepesini en düşük tutacak şekilde dağıtılır. Veri: Low Carbon London (UKPN; Tindemans 2023, "
             "CC BY 4.0).", fontsize=8, color=MUTED)
    fig.tight_layout()
    _save(fig, name)


def demo_days():
    """The two evening demo days, chosen by a stated rule (first test day of each kind)."""
    pred = pd.read_csv(config.OUTPUT_DIR / "predictions_test.csv", parse_dates=["timestamp"])
    pred = pred[pred["complete_day"]]
    from . import flexibility
    out = {}
    for date, day in pred.groupby("date"):
        day = day.sort_values("hour")
        f, a = day["pred_random_forest"].to_numpy(), day["target_kw"].to_numpy()
        r = {x["plan"]: x for x in flexibility.evaluate_day(f, a, str(date)[:10])}
        if "shift" not in out and r["flexibility"]["start"] == 22 and \
                r["flexibility"]["actual_peak_kw"] <= r["usual"]["actual_peak_kw"] + 1e-6:
            out["shift"] = (str(date)[:10], f, a, r)
        if "stay" not in out and r["flexibility"]["start"] == 18 and \
                r["timer"]["actual_peak_kw"] > r["flexibility"]["actual_peak_kw"] + 1e-6:
            out["stay"] = (str(date)[:10], f, a, r)
        if len(out) == 2:
            break
    return out


def demo_evening(name="demo_evening.png", figsize=(12, 4.2)):
    """One home, two evenings: the midnight forecast and the advice it leads to."""
    days = demo_days()
    if len(days) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, key in zip(axes, ("shift", "stay"), strict=True):
        date, f, a, r = days[key]
        hours = np.arange(24)
        ax.axvspan(16.5, 21.5, color=COLORS["previous_day"], alpha=0.08, lw=0)
        ax.bar(hours, f, color="#b9d3f2", width=0.82, label="Gece 00.00 tahmini")
        st = r["flexibility"]["start"]
        ax.bar([st, st + 1], [1, 1], bottom=f[[st, st + 1]], color=COLORS["random_forest"], width=0.82,
               label="Makine (öneri)")
        if st != 22:
            ax.bar([22, 23], [1, 1], bottom=f[[22, 23]], color="none", edgecolor=COLORS["previous_day"], hatch="///",
                   width=0.82, lw=1.2, label="22.00'de olsaydı")
        else:
            ax.bar([18, 19], [1, 1], bottom=f[[18, 19]], color="none", edgecolor="#9aa8b8", hatch="///", width=0.82,
                   lw=1.2, label="Her zamanki 18.00")
        d = pd.Timestamp(date)
        months = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım",
                  "Aralık"]
        when = f"{d.day} {months[d.month - 1]} {d.year}"
        if key == "shift":
            head = f"{when} · Öneri: 22.00'de başlat"
            sub = (f"Puant dışı; tahmini ev tepesi {tr_num(r['usual']['predicted_peak_kw'], 2)} → "
                   f"{tr_num(r['flexibility']['predicted_peak_kw'], 2)} kW. Gerçekte: tepe değişmedi, 2 kWh puanttan çıktı.")
        else:
            head = f"{when} · Öneri: her zamanki 18.00"
            sub = (f"22.00 tahmini tepeyi {tr_num(r['usual']['predicted_peak_kw'], 2)} → "
                   f"{tr_num(r['timer']['predicted_peak_kw'], 2)} kW'a çıkarırdı; uygulama rutine dokunmaz.")
        ax.set_title(head, fontsize=12)
        ax.text(0.0, -0.24, sub, transform=ax.transAxes, fontsize=9.5, color=INK_2, va="top")
        _hour_axis(ax)
        ax.yaxis.set_major_formatter(COMMA2)
        ax.legend(loc="upper left", fontsize=8.5)
    axes[0].set_ylabel("Ortalama güç (kW)")
    axes[1].tick_params(labelleft=True)
    fig.tight_layout()
    _save(fig, name)


def turkey_monthly(name="turkey_monthly.png", figsize=(11, 4.8), title=True, note=True, fs=1.0):
    """12 months of EPİAŞ hourly consumption: the shape of each day, its peak hour, and puant vs 22-24."""
    path = config.OUTPUT_DIR / "turkey_demand_monthly.json"
    if not path.exists():
        return
    tm = json.loads(path.read_text(encoding="utf-8"))
    days = tm["days"]
    months = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
    labels = [f"{months[int(d['date'][5:7]) - 1]} {d['date'][2:4]}" for d in days]
    rel = np.array([np.array(d["hours_gw"]) / max(d["hours_gw"]) for d in days])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [3.2, 1]}, sharey=True)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=9 * fs)
        ax.xaxis.label.set_size(10 * fs)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("load", ["#eef3fa", "#9ec5f4", "#2a78d6", "#123f7a"])
    im = ax1.imshow(rel, aspect="auto", cmap=cmap, vmin=0.6, vmax=1.0, extent=(-0.5, 23.5, len(days) - 0.5, -0.5))
    cb = fig.colorbar(im, ax=ax1, orientation="horizontal", fraction=0.045, pad=0.16 if fs <= 1 else 0.25, aspect=40)
    cb.set_ticks([0.6, 0.8, 1.0], labels=["%60", "%80", "%100 (günün en yüksek saati)"])
    cb.ax.tick_params(labelsize=8 * fs, length=0)
    cb.outline.set_visible(False)
    a, b = tm["puant_window"]
    ax1.add_patch(plt.Rectangle((a - 0.5, -0.5), b - a, len(days), fill=False, edgecolor=COLORS["previous_day"], lw=2.2))
    ax1.text((a + b - 1) / 2, -0.75, "puant 17.00–22.00", ha="center", va="bottom", fontsize=9.5 * fs,
             color=COLORS["previous_day"], fontweight="bold")
    for i, d in enumerate(days):
        ax1.scatter([d["peak_hour"]], [i], s=46 * fs, color="white", edgecolor=INK, linewidth=1.2, zorder=3)
    ax1.set_yticks(range(len(days)), labels)
    step = 3 if fs <= 1 else 6
    ax1.set_xticks(range(0, 24, step), [hhmm(h) for h in range(0, 24, step)])
    ax1.set_xlabel("Saat (beyaz nokta: günün en yüksek saati)", fontsize=10 * fs)
    ax1.grid(False)
    gap = [d["puant_mean_gw"] - d["late_mean_gw"] for d in days]
    ax2.barh(range(len(days)), gap, color=COLORS["previous_day"], height=0.62)
    for i, g in enumerate(gap):
        ax2.text(g + 0.1, i, tr_num(g, 1), va="center", fontsize=8.5 * fs, color=INK)
    ax2.set_xlim(0, max(gap) * 1.3)
    ax2.set_xlabel("Puant − 22.00–24.00 (GW)", fontsize=10 * fs)
    ax2.grid(axis="y", visible=False)
    ax2.set_title("Puant daha yüklü:\n12 ayın 12'sinde", fontsize=10.5 * fs)
    if title:
        fig.suptitle(f"Türkiye, {tm['n_days']} ay: günün zirvesi {tm['days_peak_in_puant']} ayda puantta, "
                     f"{tm['days_peak_daytime']} ayda gündüz", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    dmy = lambda x: pd.Timestamp(x).strftime("%d.%m.%Y")  # noqa: E731
    if note:
        fig.text(0.01, -0.03, "Kaynak: EPİAŞ Türkiye Elektrik Piyasası Günlük Raporları, her ay ortadaki bir hafta içi gün "
                 "(tatil ve Ramazan hariç) "
                 f"({dmy(tm['first_date'])} – {dmy(tm['last_date'])}), saatlik tüketim. Renk: o günün en yüksek saatine oranla "
                 "talep.", fontsize=8, color=MUTED)
    fig.tight_layout()
    _save(fig, name)


def rule_comparison(m: dict, name="rule_comparison.png", figsize=(8.4, 4.0)):
    """First rule (earliest start on ties) vs household rule (keep the routine unless the forecast shows a gain)."""
    pub = m["scheduling"]["random_forest"]["published_breakdown"]
    hh = m["scheduling"]["random_forest"]["household_breakdown"]
    rows = [("Saat değişikliği\nistenen gün", pub["moved_days"], hh["moved_days"]),
            ("Ev tepesinin\ndüştüğü gün", pub["when_moved"]["improved"], hh["when_moved"]["improved"]),
            ("Ev tepesinin\nyükseldiği gün", pub["when_moved"]["worsened"], hh["when_moved"]["worsened"])]
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(rows))
    b1 = ax.barh(y - 0.19, [r[1] for r in rows], 0.36, color="#9aa8b8", label="İlk kural: eşitlikte en erken saat")
    b2 = ax.barh(y + 0.19, [r[2] for r in rows], 0.36, color=COLORS["random_forest"],
                 label="Hane kuralı: kazanç yoksa rutine dokunma")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center",
                    fontsize=11, fontweight="bold", color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(r[1] for r in rows) * 1.18)
    ax.set_xlabel(f"Gün sayısı · {pub['n_days']} test günü · 1 kW × 2 saat, her zamanki saat 16.00")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=9.5)
    _save(fig, name)


def flexibility_france(m: dict, name="flexibility_france.png", figsize=(11, 3.6)):
    """France, same 186 days: energy moved out of puant vs days the home's peak rose, per plan."""
    fx = m.get("flexibility_exploratory")
    if not fx:
        return
    plans = [("usual", "Her zamanki\n18.00", "#c9c8c2"), ("timer", "Sabit 22.00", "#9aa8b8"),
             ("peak", "Yalnız ev\ntepesi", COLORS["same_hour_median_7d"]), ("flexibility", "GridPredict\nesneklik",
                                                                                COLORS["random_forest"])]
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, key, title_ in ((axes[0], "shifted_kwh", "Puant (17–22) dışına taşınan cihaz enerjisi (kWh)"),
                            (axes[1], "days_worsened", "Ev tepesinin yükseldiği gün")):
        vals = [fx["plans"][k][key] for k, _, _ in plans]
        bars = ax.bar(range(4), vals, color=[c for _, _, c in plans], width=0.62)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:,.0f}".replace(",", "."), ha="center",
                    va="bottom", fontsize=10, fontweight="bold", color=INK)
        ax.set_xticks(range(4), [lab for _, lab, _ in plans], fontsize=9)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.grid(axis="x", visible=False)
        ax.set_title(title_, fontsize=11)
    fig.tight_layout()
    _save(fig, name)


def turkey_carbon(name="turkey_carbon.png", figsize=(11, 4.4), title=True):
    """Average carbon intensity of licensed generation by hour (EPİAŞ, 12 months) and generation shares by window."""
    path = config.OUTPUT_DIR / "turkey_carbon.json"
    if not path.exists():
        return
    cb = json.loads(path.read_text(encoding="utf-8"))
    hourly = cb["hourly_g_per_kwh"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [2.1, 1]})
    for (a, b), col, lab in (((17, 22), COLORS["previous_day"], "puant 17–22"), ((22, 24), COLORS["random_forest"],
                                                                                   "22–24"),
                             ((10, 16), COLORS["same_hour_mean_7d"], "gündüz 10–16")):
        ax1.axvspan(a - 0.5, b - 0.5, color=col, alpha=0.12, lw=0)
        ax1.text((a + b - 1) / 2, 0.02, lab, transform=ax1.get_xaxis_transform(), ha="center", va="bottom", fontsize=9,
                 color=col, fontweight="bold")
    ax1.plot(range(24), hourly, color=INK, lw=2.4, marker="o", ms=4)
    ax1.set_xticks(range(0, 24, 3), [hhmm(h) for h in range(0, 24, 3)])
    ax1.set_xlim(-0.5, 23.5)
    lo, hi = min(hourly), max(hourly)
    ax1.set_ylim(lo - 0.35 * (hi - lo), hi + 0.25 * (hi - lo))
    ax1.set_ylabel("g CO₂e / kWh (ortalama)")
    ax1.set_xlabel("Saat")
    w = cb["windows_g_per_kwh"]
    ax1.set_title(f"Puant {tr_num(w['puant_17_22'], 0)} · 22–24 {tr_num(w['gece_22_24'], 0)} · gündüz "
                  f"{tr_num(w['gunduz_10_16'], 0)} g/kWh", fontsize=11)
    share = cb["generation_share_by_window"]
    groups = [("Kömür ve linyit", ("lig", "coal"), "#5b5a56"), ("Doğal gaz", ("gas", "oil"), COLORS["previous_day"]),
              ("Hidro", ("hyd",), COLORS["random_forest"]), ("Rüzgâr, güneş, diğer", ("wnd", "sun", "geo", "bio", "wh"),
                                                             COLORS["same_hour_median_7d"])]
    wins = [("puant_17_22", "Puant"), ("gece_22_24", "22–24"), ("gunduz_10_16", "Gündüz")]
    left = np.zeros(len(wins))
    for lab, keys, col in groups:
        vals = np.array([100 * sum(share[k][x] for x in keys) for k, _ in wins])
        ax2.barh(range(len(wins)), vals, left=left, color=col, height=0.6, label=lab, edgecolor=SURFACE, linewidth=1)
        for i, v in enumerate(vals):
            if v >= 9:
                ax2.text(left[i] + v / 2, i, f"%{tr_num(v, 0)}", ha="center", va="center", fontsize=8.5, color="white")
        left += vals
    ax2.set_yticks(range(len(wins)), [lab for _, lab in wins])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Lisanslı üretimdeki pay (%)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, frameon=False)
    ax2.grid(axis="y", visible=False)
    if title:
        pct = cb["puant_to_gece_delta_pct"]
        sign = "+" if pct >= 0 else "−"
        fig.suptitle(f"Türkiye, {tr_int_plain(cb['hours'])} saat (Aralık 2025 – Kasım 2026): puanttan 22.00'ye "
                     f"kaydırmanın karbon etkisi {sign}%{tr_num(abs(pct), 1)}", x=0.01, ha="left", fontsize=12,
                     fontweight="bold", color=INK)
    fig.text(0.01, -0.05, "Veri: EPİAŞ Şeffaflık, Gerçek Zamanlı Üretim (TEİAŞ); yalnızca lisanslı üretim, lisanssız güneş "
             "yok. Katsayılar: IPCC AR5 yaşam döngüsü medyanları. Ortalama yoğunluk, marjinal değil.", fontsize=8,
             color=MUTED)
    fig.tight_layout()
    _save(fig, name)


def tr_int_plain(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def make_all_figures() -> None:
    pred, daily, m = _load()
    pred["date"] = pred["date"].astype(str)
    day = m["default_demo_date"]
    forecast_day(pred, day)
    schedule_day(pred, daily, day)
    schedule_summary(m)
    example_week()
    mae_by_hour()
    test_metrics(m)
    peak_flattening()
    data_coverage()
    feature_importance()
    average_profile()
    walk_forward()
    window_comparison()
    opportunity_breakdown(m)
    demo_story(pred, daily, day)
    # Compact variants for the slides: same content, smaller canvas -> larger text once placed.
    forecast_day(pred, day, name="slide_forecast_demo_day.png", figsize=(8, 5.6))
    schedule_summary(m, name="slide_schedule_summary.png", figsize=(9.2, 3.6))
    example_week(name="slide_example_week.png", figsize=(8.4, 4.2))
    average_profile(name="slide_average_profile.png", figsize=(5.6, 3.9))
    walk_forward(name="slide_walk_forward.png", figsize=(9, 6.2))
    window_comparison(name="slide_window_comparison.png", figsize=(7.4, 4.4))
    opportunity_breakdown(m, name="slide_opportunity_breakdown.png", figsize=(8.4, 3.9))
    demo_story(pred, daily, day, name="slide_demo_story.png", figsize=(11, 4.4))
    mae_by_hour(name="slide_mae_by_hour.png")
    external_validation()
    external_validation(name="slide_external_validation.png", figsize=(12.4, 4.2), suptitle=False)
    rule_comparison(m)
    flexibility_france(m)
    turkey_monthly()
    aggregate_profile()
    feeder_lcl()
    feeder_coord()
    feeder_coord(name="slide_feeder_coord.png", figsize=(12.4, 4.3), title=False)
    demo_evening()
    feeder_lcl(name="slide_feeder_lcl.png", figsize=(12.4, 4.3), title=False)
    aggregate_profile(name="slide_aggregate_profile.png", figsize=(8.6, 4.2), title=False)
    turkey_monthly(name="slide_turkey_monthly.png", figsize=(6.7, 4.25), title=False, note=False, fs=1.3)
    turkey_carbon()
    turkey_carbon(name="slide_turkey_carbon.png", figsize=(12.4, 4.2), title=False)
    print(f"[gridpredict] figures written to {config.FIGURE_DIR}")
