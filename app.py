"""GridPredict - Streamlit demosu (Türkçe arayüz).

Çalıştırma:  .venv/bin/streamlit run app.py
Model burada yeniden eğitilmez; önceden hesaplanmış test tahminleri okunur.
"""
from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from gridpredict import app_logic, config, flexibility, own_data
from gridpredict.config import ApplianceScenario
from gridpredict.textfmt import DAYS_TR_SHORT, hhmm, iyelik, iyelik_de, saat_de, saat_e, saat_i, tr_date, tr_num

st.set_page_config(page_title="GridPredict", page_icon="⚡", layout="wide")

BLUE, ORANGE, AQUA, VIOLET, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4"
INK, BASE, MUTED = "#0b0b0b", "#c9c8c2", "#8a8984"
GOOD, BAD, NEUTRAL = "#0ca30c", "#d03b3b", "#b4b3ad"
METHOD_COLORS = {"random_forest": BLUE, "previous_day": ORANGE, "previous_week": AQUA,
                 "same_hour_median_7d": VIOLET, "same_hour_mean_7d": MAGENTA}
DEMO_METHODS = ["random_forest", "same_hour_median_7d", "same_hour_mean_7d", "previous_day", "previous_week"]
PLAN_COLORS = {"Her zamanki saat": ORANGE, "GridPredict önerisi": BLUE, "Sizin seçiminiz": VIOLET}
NUM = "replace(format(datum.value, '.1f'), '.', ',')"
HOUR = "(datum.value < 10 ? '0' : '') + datum.value + '.00'"
OUTCOME_TR = {"improved": "Tepe düştü", "unchanged": "Fark yok", "worsened": "Tepe yükseldi"}
FIG = config.FIGURE_DIR
TOL = config.TIE_TOLERANCE_KW
# Streamlit's file uploader has no Turkish labels; show Turkish text in its button and size note.
_UP = '[data-testid="stFileUploaderDropzone"]'
UPLOADER_TR_CSS = (
    "<style>"
    f'{_UP} [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p{{font-size:0}}'
    f'{_UP} [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p::after'
    '{content:"Dosya seç";font-size:0.875rem}'
    '[data-testid="stFileUploaderDropzoneInstructions"] span{font-size:0}'
    '[data-testid="stFileUploaderDropzoneInstructions"] span::after{content:"CSV · en fazla 200 MB";font-size:0.875rem}'
    "</style>"
)
PUBLISHED_LABEL = ("Yayımlanan deney · varsayılan senaryo (1 kW, 2 saat, 10.00–18.00, her zamanki saat 16.00, "
                   "eşitlikte en erken saat)")


def _data_version(*names: str) -> str:
    """Content hash of result files: cached loaders take it as an argument, so a redeploy with new outputs never
    serves results cached from an older deployment (st.cache_data keys on the function's code, not on the files)."""
    import hashlib
    h = hashlib.sha256()
    for name in names:
        path = config.OUTPUT_DIR / name
        h.update(path.read_bytes() if path.exists() else b"<missing>")
    return h.hexdigest()


@st.cache_data(show_spinner=False)
def _load(version: str):
    res = app_logic.load_results()
    context = pd.read_csv(config.OUTPUT_DIR / "hourly_context.csv", parse_dates=["timestamp"], index_col="timestamp")
    checks = json.loads((config.OUTPUT_DIR / "verification.json").read_text(encoding="utf-8"))
    quality = json.loads((config.OUTPUT_DIR / "data_quality.json").read_text(encoding="utf-8"))
    return (res.predictions, res.daily, res.metrics, res.complete_days, res.day_status, context["power_kw"],
            checks, quality)


try:
    pred, daily, M, DAYS, STATUS, CONTEXT, CHECKS, QUALITY = _load(_data_version(
        "metrics.json", "verification.json", "data_quality.json", "predictions_test.csv", "daily_test.csv"))
except FileNotFoundError:
    st.error("Sonuç dosyaları bulunamadı. Önce terminalde `.venv/bin/python -m gridpredict run` komutunu çalıştırın.")
    st.stop()
RES = app_logic.Results(pred, daily, M, DAYS, STATUS)
ALL_DAYS = RES.all_days


def kw(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{tr_num(x, d)} kW"


@st.cache_data(show_spinner=False)
def _period(method: str, policy: str, power: float, duration: int, w0: int, w1: int, fixed: int) -> pd.DataFrame:
    sc = ApplianceScenario(power_kw=power, duration_h=duration, window_start=w0, window_end=w1, fixed_start=fixed)
    rows = []
    for d in DAYS:
        v = app_logic.day_view(RES, d, method, sc, policy)
        k, r = v["known_at_midnight"], v["revealed"]
        rows.append({"date": d, "improvement_kw": r["improvement_kw"], "outcome": r["outcome"],
                     "start": k["recommended_start"], "moved": k["recommended_start"] != sc.fixed_start,
                     "opportunity": r["opportunity"], "mae": r["daily_mae_kw"]})
    return pd.DataFrame(rows)


def tr_table(df: pd.DataFrame) -> pd.DataFrame:
    """Numbers as Turkish text (decimal comma, '−' sign); missing values shown as '—'."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]) or (out[col].dtype == object and
                                                      out[col].map(lambda v: isinstance(v, float) or v is None).all()):
            digits = 1 if ("(%)" in col or "(kWh)" in col) else (2 if "tepe (kW)" in col else 3)
            out[col] = [("—" if v is None or (isinstance(v, float) and np.isnan(v)) else tr_num(v, digits))
                        for v in out[col]]
    return out


def _segments(hours, values, label):
    """Long frame with a segment id that changes at every gap, so lines break at missing hours."""
    v = np.asarray(values, dtype=float)
    seg = np.cumsum(np.isnan(v))
    return pd.DataFrame({"hour": hours, "kW": v, "Seri": label, "seg": [f"{label}-{s}" for s in seg]}).dropna()


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Ayarlar")
day = st.sidebar.selectbox(
    "Test günü", ALL_DAYS, index=ALL_DAYS.index(M["default_demo_date"]), key="day",
    format_func=tr_date,
    help=(f"Test dönemindeki {len(ALL_DAYS)} günün hepsi. {M['coverage']['forecastable_test_days']} günde 24 saatin "
          f"Random Forest tahmini var; ortak değerlendirme {len(DAYS)} günü kapsıyor. Varsayılan: ilk tam "
          "test günü."))
method = st.sidebar.radio(
    "Tahmin yöntemi", DEMO_METHODS, index=0, key="method",
    format_func=lambda m: config.METHOD_LABELS_TR[m] + {"random_forest": " (araştırma modeli)",
                                                        "same_hour_median_7d": " (üründeki yöntem; aynı isabet)",
                                                        "same_hour_mean_7d": " (sonradan eklenen kıyas)",
                                                        "previous_day": " (taban)", "previous_week": " (taban)"}[m])
policy = st.sidebar.radio(
    "Öneri kuralı", list(config.POLICIES), index=0, key="policy", format_func=lambda p: config.POLICY_LABELS_TR[p],
    help="Hane kuralı, her zamanki saat en düşük tahmini tepeyle berabere kaldığında saati değiştirmez. "
         "Yayımlanan deney kuralı eşitlikte en erken saati seçer; sunumdaki ilk sonuçlar bu kurala aittir.")
reveal = st.sidebar.toggle("Gerçek ölçümleri göster", value=False, key="reveal",
                           help="Kapalıyken yalnızca gece 00.00'da bilinebilecek bilgiler görünür.")

scenario, scenario_error = None, None
with st.sidebar.expander("Cihaz ve alışkanlık", expanded=False):
    st.caption("Varsayılan: 1 kW, 2 saat, 10.00–18.00 arasında bitmeli, her zamanki başlangıç 16.00.")
    power = st.slider("Cihaz gücü (kW)", 0.5, 3.0, 1.0, 0.5, key="power")
    duration = st.slider("Çalışma süresi (saat)", 1, 4, 2, key="duration")
    window = st.slider("İzinli zaman aralığı (bu saatte başlar, bu saate kadar biter)", 0, 24, (10, 18),
                       format="%d.00", key="window")
    starts = list(range(window[0], window[1] - duration + 1))
    if not starts:
        scenario_error = (f"Makine bu aralığa sığmıyor: {duration} saatlik bir çalışma için pencere en az {duration} "
                          f"saat olmalı, seçilen pencere {window[1] - window[0]} saat. Yanlış ayarla öneri "
                          "göstermemek için öneri kapatıldı; pencereyi genişletin ya da süreyi kısaltın.")
        st.error(scenario_error)
    else:
        fixed_default = 16 if 16 in starts else starts[0] if window[0] >= 17 else starts[-1]
        if st.session_state.get("fixed") not in starts:
            st.session_state["fixed"] = fixed_default
        fixed = st.selectbox("Her zamanki başlangıç saati", starts, key="fixed", format_func=hhmm)
        scenario = ApplianceScenario(power_kw=power, duration_h=duration, window_start=window[0],
                                     window_end=window[1], fixed_start=fixed)
is_default = scenario == config.DEFAULT_SCENARIO
st.sidebar.caption("İpucu: Pencereyi 18–24 yapın; her zamanki saat 18.00 olur. Bu, sunumdaki akşam puantı "
                   "senaryosudur.")

# ------------------------------------------------------------------ header
st.title("⚡ GridPredict")
st.markdown("**Akşam puantını evler arasında akıllıca dağıtan gece tavsiyesi.** Her gece evin yarınki 24 saatini "
            "tahmin ediyor, dağıtım şirketinin yoğun saatlerine bakıyor ve evleri, kendi en yüksek saatlik "
            "tüketimlerini artırmayan farklı saatlere dağıtıyoruz. İlk sekme dağıtım şirketinin gördüğü tablo (Londra'da gerçek "
            "akıllı sayaç verisi), ikinci sekme tek bir hanenin akşamı (Fransa'da gerçek bir hane). Tüm sonuçlar "
            "kaydedilmiş yük üzerinde simülasyondur.")
if scenario is not None and not is_default:
    st.warning(f"Özel senaryo açık: {tr_num(scenario.power_kw, 1)} kW × {scenario.duration_h} saat, "
               f"{hhmm(scenario.window_start)}–{hhmm(scenario.window_end)}, her zamanki saat "
               f"{hhmm(scenario.fixed_start)}. Bu sayfadaki öneriler ve sonuçlar bu senaryo için yeniden hesaplandı; "
               "sunumdaki sayılar varsayılan senaryoya aittir.")

tab_grid, tab_flex, tab_day, tab_period, tab_leak, tab_data, tab_own = st.tabs(
    ["Dağıtım şirketi (100 evlik grup)", "Akşam puantı: tek ev", "Gündüz: evin kendi tepesi",
     "Tüm test dönemi (geriye dönük)", "Sızıntı kontrolü", "Veri ve yöntem", "Kendi verinle dene"])

view = app_logic.day_view(RES, day, method, scenario or config.DEFAULT_SCENARIO, policy)
known, rev = view["known_at_midnight"], view["revealed"]
hours = view["hours"]
status = known["status"]
x_hour = alt.X("hour:Q", title="Saat", scale=alt.Scale(domain=[0, 23]),
               axis=alt.Axis(values=list(range(0, 24, 2)), labelExpr=HOUR))
y_axis = alt.Axis(labelExpr=NUM)

# ================================================================== tab 0: distribution company
GRID_PLANS = {"usual": "Bugün (her zamanki saat)", "timer": "Sabit 22.00 zamanlayıcı", "random_all": "Rastgele saat (18–22)",
              "flexibility": "Esneklik kuralı (tek başına)", "coordinated": "GridPredict koordineli"}
GRID_COLORS = {"Bugün (her zamanki saat)": MUTED, "Sabit 22.00 zamanlayıcı": ORANGE, "Rastgele saat (18–22)": AQUA,
               "Esneklik kuralı (tek başına)": VIOLET, "GridPredict koordineli": BLUE}
GRID_VARIANTS = {(False, 100): "base", (False, 50): "accept_50", (False, 30): "accept_30", (False, 10): "accept_10",
                 (True, 100): "varied_usual", (True, 50): "varied_accept_50", (True, 30): "varied_accept_30"}


@st.cache_data(show_spinner=False)
def _load_grid(version: str):
    path = config.OUTPUT_DIR / "feeder_sensitivity.json"
    if not path.exists():
        return None, None
    sv = json.loads(path.read_text(encoding="utf-8"))["variants"]
    diff = json.loads((config.OUTPUT_DIR / "tariff_illustration.json").read_text(encoding="utf-8"))
    return sv, diff["puant_minus_gece_tl_per_kwh"]


with tab_grid:
    st.subheader("Dağıtım şirketi ekranı: 100 evlik bir grubun akşamı")
    SV, TL_DIFF = _load_grid(_data_version("feeder_sensitivity.json", "tariff_illustration.json"))
    if SV is None:
        st.info("Londra sonuçları bu kurulumda yok (outputs/feeder_sensitivity.json).")
    else:
        st.markdown("Londra'da gerçek akıllı sayaç verisi (Low Carbon London, 2013): önceki testte kullanılmayan "
                    "**1.000 ev**, 100 evlik 10 grup, her grup yaklaşık bir yıl. Her evde 1 kW × 2 saatlik bir çamaşır "
                    "makinesi haftada ~4 gün çalışıyor; puant **17.00–22.00**. Aşağıda grubun ortalama akşam yükü.")
        g1, g2 = st.columns(2)
        habit = g1.radio("Evlerin her zamanki saati", ["varied", "same"], key="grid_habit", horizontal=True,
                         format_func=lambda v: {"varied": "Farklı (18.00–21.00)",
                                                "same": "Hepsi 18.00 (önceden yazılmış test)"}[v])
        varied = habit == "varied"
        options = [30, 50, 100] if varied else [10, 30, 50, 100]
        accept = g2.select_slider("Katılım oranı (öneriyi kullanan evler)", options=options, value=50, key="grid_accept",
                                  format_func=lambda a: f"%{a}")
        name = GRID_VARIANTS[(varied, accept)]
        res = SV[name]["plans"]
        today = res["usual"]["mean_group_peak_kw"]
        st.markdown("**Grubun günlük tepesi, ortalama**")
        cols = st.columns(5)
        short = {"usual": "Bugün", "timer": "Sabit 22.00", "random_all": "Rastgele saat", "flexibility": "Esneklik kuralı",
                 "coordinated": "GridPredict koordineli"}
        for col, key in zip(cols, GRID_PLANS, strict=True):
            peak = res[key]["mean_group_peak_kw"]
            # Streamlit reads the arrow from a leading ASCII '-', so the sign is written with '-' here.
            delta = None if key == "usual" else f"{peak - today:+.1f} kW bugüne göre".replace(".", ",")
            col.metric(short[key], f"{tr_num(peak, 1)} kW", delta, delta_color="inverse", help=GRID_PLANS[key])
        prof = pd.DataFrame([{"Saat": h, "kW": v, "Seçenek": GRID_PLANS[k]}
                             for k in GRID_PLANS for h, v in enumerate(res[k]["mean_group_profile_kw"])])
        band = alt.Chart(pd.DataFrame({"a": [17], "b": [22]})).mark_rect(color="#fdf0cc", opacity=0.8).encode(
            x="a:Q", x2="b:Q")
        lines = alt.Chart(prof).mark_line(strokeWidth=2.5).encode(
            x=alt.X("Saat:Q", title="Saat", scale=alt.Scale(domain=[0, 23]),
                    axis=alt.Axis(values=list(range(0, 24, 2)), labelExpr=HOUR)),
            y=alt.Y("kW:Q", title="Grubun ortalama yükü (kW)", axis=y_axis),
            color=alt.Color("Seçenek:N", scale=alt.Scale(domain=list(GRID_COLORS), range=list(GRID_COLORS.values())),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Seçenek", "Saat", alt.Tooltip("kW:Q", format=".1f")])
        st.altair_chart((band + lines).properties(height=330), width="stretch")
        st.caption("Sarı bant: puant (17.00–22.00). Eğri, grubun bütün günlerinin ortalamasıdır; üstteki tepe değerleri "
                   "ise her günün kendi tepesinin ortalaması.")
        table_plans = {k: v for k, v in {**GRID_PLANS, "even_stagger": "Eşit dağıtım (tahminsiz)"}.items() if k in res}
        rows = [{"Seçenek": label, "Grubun günlük tepesi (kW)": res[k]["mean_group_peak_kw"],
                 "Bugüne göre (kW)": res[k]["mean_group_peak_kw"] - today,
                 "Puanttan kayan (kWh/gün)": res[k]["mean_shifted_kwh_per_group_day"],
                 "Kayıp göstergesi (%)": 100 * res[k]["loss_proxy_vs_usual"]} for k, label in table_plans.items()]
        table = pd.DataFrame(rows)
        table["Grubun günlük tepesi (kW)"] = [tr_num(v, 1) for v in table["Grubun günlük tepesi (kW)"]]
        table["Bugüne göre (kW)"] = [tr_num(v, 1, signed=True) for v in table["Bugüne göre (kW)"]]
        table["Puanttan kayan (kWh/gün)"] = [tr_num(v, 0) for v in table["Puanttan kayan (kWh/gün)"]]
        table["Kayıp göstergesi (%)"] = [tr_num(v, 1, signed=True) for v in table["Kayıp göstergesi (%)"]]
        st.dataframe(table, hide_index=True)
        co = res["coordinated"]
        kwh = 10 * co["mean_shifted_kwh_per_group_day"]
        cb = SV[name]["combined_1000"]["plans"]
        st.info(f"**1.000 evin toplam yükü:** GridPredict ile akşam tepesi bugüne göre "
                   f"{tr_num(cb['coordinated']['mean_drop_vs_usual_kw'], 0)} kW düşük "
                   f"({tr_num(cb['usual']['mean_peak_kw'], 0)} → {tr_num(cb['coordinated']['mean_peak_kw'], 0)} kW; "
                   f"katılanlar 22.00'de: {tr_num(cb['timer']['mean_peak_kw'], 0)} kW); günde ~{tr_num(kwh, 0)} kWh "
                   f"puanttan kayar (çok zamanlı tarifede ~{f'{kwh * TL_DIFF:,.0f}'.replace(',', '.')} TL/gün, EPDK 4 Nisan 2026, "
                   "vergiler hariç; örnek hesap).")
        if res["timer"]["mean_group_peak_kw"] < co["mean_group_peak_kw"]:
            st.warning("Bu katılımda katılan evlerin hepsini 22.00'ye almak grubun tepesini "
                       f"{tr_num(co['mean_group_peak_kw'] - res['timer']['mean_group_peak_kw'], 1)} kW daha çok düşürüyor; "
                       "ama evin kendi en yüksek tüketimini gözetmiyor. Koordinasyonun değeri katılım arttıkça büyür.")
        elif varied and accept == 100:
            st.warning("Evlerin saatleri farklıyken herkesin 22.00'ye geçmesi grubun tepesini bugünkünden yükseltiyor: "
                       "tarife tek başına yeni bir tepe yaratır.")
        if name == "base":
            st.caption("Önceden yazılmış test (gridpredict/feeder_coord.py; protokol ve başarı ölçütü sonuçtan önce "
                       "kaydedildi). Hanenin yarın çalıştıracağını bilmeden de sonuç neredeyse aynı: "
                       f"{tr_num(SV['no_intent']['plans']['coordinated']['mean_group_peak_kw'], 1)} kW.")
        else:
            st.caption("Duyarlılık analizi: aynı evler, sonuçlar görüldükten sonra eklendi; kurallar değişmedi "
                       "(gridpredict/feeder_sensitivity.py). Katılmayan evler her zamanki saatinde kalır.")
        st.caption("Karbon: EPİAŞ'ın bir yıllık saatlik üretim verisinde (IPCC yaşam döngüsü katsayıları) puant 338, "
                   "22.00–24.00 342 g CO₂e/kWh; puanttan geceye kaydırmak iklim için pratikte nötr. Değer şebeke "
                   "tepesinde (gridpredict/carbon.py).")
        st.caption("Kaynak: Tindemans (2023), Low Carbon London smart meter data, 4TU, CC BY 4.0 (UK Power Networks). "
                   "Grup, haritalanmış bir dağıtım hattı değildir. Cihaz her planda aynı enerjiyi tüketir; simülasyon.")

# ================================================================== tab 1: one day
with tab_day:
    usual = scenario.fixed_start if scenario else None
    if scenario is not None:
        st.markdown(f"#### Çamaşır makinesini normalde **{saat_de(usual)}** çalıştırıyorsunuz. "
                    "Bu tahmini görseydiniz saati değiştirir miydiniz?")
    st.subheader(f"1 · Gece 00.00'da bilinenler — {tr_date(day)}")
    st.caption("Bu bölümdeki her şey yalnızca o günden önceki ölçümlerle hesaplandı.")
    if status == "insufficient_history":
        st.warning("Bu gün için tam bir tahmin yapılamadı. " + known["missing_history_text"])

    label_fc = f"Tahmin: {config.METHOD_LABELS_TR[method]}"
    label_act = "Gerçek ölçüm (sonradan)"
    lines = [_segments(hours, known["forecast_kw"], label_fc)]
    if reveal:
        lines.append(_segments(hours, rev["actual_kw"], label_act))
    long = pd.concat(lines)
    domain = [label_fc] + ([label_act] if reveal else [])
    layers = []
    if scenario is not None:
        layers.append(alt.Chart(pd.DataFrame({"a": [scenario.window_start - 0.5], "b": [scenario.window_end - 0.5]}))
                      .mark_rect(color=MUTED, opacity=0.12).encode(x="a:Q", x2="b:Q"))
    if method == "random_forest" and known["forecast_available"]:
        band = pd.DataFrame({"hour": hours, "low": known["interval_low_kw"], "high": known["interval_high_kw"]})
        layers.append(alt.Chart(band).mark_area(color=BLUE, opacity=0.13).encode(
            x=x_hour, y=alt.Y("low:Q", title="Ortalama güç (kW)", axis=y_axis), y2="high:Q"))
    if not long.empty:
        layers.append(alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
            x=x_hour, y=alt.Y("kW:Q", title="Ortalama güç (kW)", axis=y_axis), detail="seg:N",
            color=alt.Color("Seri:N", scale=alt.Scale(domain=domain, range=[METHOD_COLORS[method], INK][:len(domain)]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("hour:Q", title="Saat"), alt.Tooltip("kW:Q", title="kW", format=".3f"), "Seri:N"]))
    if layers:
        st.altair_chart(alt.layer(*layers).properties(height=320), width="stretch")
    if method == "random_forest" and known["forecast_available"]:
        st.caption("Açık mavi bant: doğrulama döneminin hatalarından saat saat kurulan, %80 kapsamayı hedefleyen "
                   "ampirik bir hata bandı. Test döneminde gerçek değerlerin "
                   f"%{iyelik(tr_num(100 * M['interval']['empirical_test_coverage'], 1))} bandın içinde kaldı. "
                   "Gri alan: makinenin çalışabileceği saatler.")

    if scenario is None:
        st.error(scenario_error)
    else:
        rec = known["recommended_start"]
        peaks_fc = known["forecast_peaks_by_start"]
        (st.info if known["fallback"] else st.success)("**Gece yarısı tavsiyesi:** " + known["advice_text"])
        st.caption(f"Öneri kuralı: {config.POLICY_LABELS_TR[policy]}. Tahmin yöntemi: "
                   f"{config.METHOD_LABELS_TR[method]}.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tahmini tepe saati", hhmm(known["predicted_peak_hour"]) if known["forecast_available"] else "—",
                  kw(known["predicted_peak_kw"]) if known["forecast_available"] else "tahmin yok",
                  delta_color="off", delta_arrow="off")
        c2.metric("GridPredict önerisi", hhmm(rec),
                  "yedek karar" if known["fallback"] else f"tahmini tepe {kw(peaks_fc[rec])}",
                  delta_color="off", delta_arrow="off")
        c3.metric("Her zamanki saat", hhmm(usual),
                  "tahmin yok" if known["fallback"] else f"tahmini tepe {kw(peaks_fc[usual])}",
                  delta_color="off", delta_arrow="off")
        c4.metric("Makinenin enerjisi (her planda)", f"{tr_num(scenario.energy_kwh, 1)} kWh",
                  f"{tr_num(scenario.power_kw, 1)} kW × {scenario.duration_h} saat", delta_color="off", delta_arrow="off")

        # ---- the judge's own choice
        st.markdown("**Siz olsanız makineyi kaçta başlatırdınız?**")
        legal = app_logic.legal_starts(scenario)
        if "judge" not in st.session_state:
            st.session_state["judge"] = None
        stale = st.session_state["judge"]
        if app_logic.validate_judge_start(stale, scenario) is None and stale is not None:
            st.session_state["judge"] = None
            st.warning(f"Önceki seçiminiz ({hhmm(stale)}) bu pencere ve süreyle artık geçerli değil. "
                       "Lütfen yeniden seçin.")
        jc1, _ = st.columns([1, 2.4])
        jc2 = st.container()
        judge = jc1.selectbox("Başlangıç saatiniz", legal, key="judge", format_func=hhmm,
                              placeholder="Bir saat seçin",
                              help=f"Yalnızca makinenin {saat_e(scenario.window_end)} kadar bitebileceği saatler.")
        plans = app_logic.plans_table(view, judge, revealed=reveal)
        jc2.dataframe(tr_table(plans), hide_index=True, width="stretch")
        jc2.caption(f"Günlük tepe: evin o gün en yüksek saatlik ortalama gücü (kW). Her planda makine aynı "
                    f"{tr_num(scenario.energy_kwh, 1)} kWh enerjiyi kullanır; yalnızca saati değişir. Aynı saati "
                    "paylaşan planlar tek satırda gösterilir.")
        if known["forecast_available"]:
            with st.expander("Tahmine göre her başlangıç saatinin günlük tepesi"):
                st.dataframe(tr_table(pd.DataFrame({"Başlangıç": [hhmm(s) for s in peaks_fc],
                                                    "Tahmini günlük tepe (kW)": list(peaks_fc.values())})),
                             hide_index=True)

        # ---- after the reveal
        st.subheader("2 · Gün bittikten sonra ortaya çıkanlar")
        if not reveal:
            st.info("Gerçek ölçümler gizli. Kenar çubuğundaki **Gerçek ölçümleri göster** anahtarını açın.")
        elif status == "insufficient_history":
            st.info("Bu gün tam bir tahmin yapılamadığı için puanlanmıyor. Yedek karar (her zamanki saat) hiçbir "
                    "performans sonucuna katılmadı; ölçümler yukarıdaki grafikte yalnızca bilgi için gösteriliyor.")
        elif not rev["scorable"]:
            st.info(f"Bu günün ölçümleri eksik ({rev['n_measured_hours']}/24 saat). Gerçekleşen günlük tepe, geriye "
                    "dönük en iyi saat ve günün puanı **hesaplanamıyor**; bu gün performans sonuçlarına katılmadı.")
        else:
            if not rev["common_cohort"]:
                st.caption("Bu yöntem bu günü puanlayabiliyor; gün ortak 186 günlük yayımlanan karşılaştırmaya dahil değil.")
            d1, d2, d3 = st.columns(3)
            d1.metric("Gerçek tepe saati", hhmm(rev["actual_peak_hour"]), kw(rev["actual_peak_kw"]),
                      delta_color="off", delta_arrow="off")
            d2.metric("Bu günün MAE'si", kw(rev["daily_mae_kw"], 3),
                      help="Ortalama mutlak hata: tahmin her saat ortalama bu kadar kW yanıldı.")
            d3.metric("Tepe saati isabeti (±1 saat)", "Evet" if rev["peak_hour_hit"] else "Hayır")

            st.markdown("**Simülasyon:** aynı makine, kaydedilmiş gerçek yükün üstüne farklı saatlerde eklendi.")
            e1, e2, e3 = st.columns(3)
            e1.metric(f"GridPredict önerisi {hhmm(rec)} ile günlük tepe", kw(rev["actual_peak_recommended_kw"]))
            e2.metric(f"Her zamanki {hhmm(usual)} ile günlük tepe", kw(rev["actual_peak_fixed_kw"]))
            e3.metric("Fark (her zamanki − öneri)", kw(rev["improvement_kw"], 3),
                      {"improved": "öneri tepeyi düşürdü", "worsened": "öneri tepeyi yükseltti",
                       "unchanged": "fark yok"}[rev["outcome"]],
                      delta_color="normal" if rev["outcome"] != "worsened" else "inverse")

            oracle = rev["oracle_start"]
            if rev["opportunity"]:
                st.markdown(f"**Geriye dönüp bakınca:** bu gün saati değiştirmek için bir fırsat vardı. En düşük tepe "
                            f"{saat_de(oracle)} başlatmakla olurdu ({kw(rev['actual_peaks_by_start'][oracle])}, her "
                            f"zamanki saatten {kw(rev['oracle_improvement_kw'], 3)} düşük). Bunu gece yarısı kimse "
                            "bilemezdi; tavsiyeye hiç girmez.")
            else:
                st.markdown(f"**Geriye dönüp bakınca:** bu gün değiştirmek için fırsat yoktu; her zamanki {hhmm(usual)} "
                            "zaten en düşük (ya da eşit en düşük) tepeyi veriyordu. Böyle bir günde saati değiştirmek "
                            "ancak aynı kalır ya da kötüleştirir.")
            pub_start = known["published_start"]
            if policy == "household" and pub_start != rec:
                pi = rev["published_improvement_kw"]
                st.caption(f"Yayımlanan deney kuralı bu gün {saat_i(pub_start)} önermişti; gerçekleşen tepe her "
                           f"zamanki saate göre {kw(abs(pi), 3)} "
                           f"{'yükselirdi' if pi < -TOL else ('düşerdi' if pi > TOL else 'aynı kalırdı')}.")

            plan_starts = []
            for _, r in plans.iterrows():
                plan_starts.append((r["Plan"], int(r["Başlangıç"][:2])))
            bars = []
            for label, start in plan_starts:
                app_load = np.zeros(24)
                app_load[start:start + scenario.duration_h] = scenario.power_kw
                title = f"{label} · {hhmm(start)}"
                bars.append(pd.DataFrame({"hour": hours, "kW": rev["actual_kw"], "Parça": "Ölçülen ev yükü",
                                          "Plan": title, "o": 0}))
                bars.append(pd.DataFrame({"hour": hours, "kW": app_load, "Parça": "Makine", "Plan": title, "o": 1}))
            chart = alt.Chart(pd.concat(bars)).mark_bar().encode(
                x=alt.X("hour:O", title="Saat", axis=alt.Axis(labelExpr=HOUR, labelAngle=0, values=list(range(0, 24, 3)))),
                y=alt.Y("sum(kW):Q", title="Ortalama güç (kW)", axis=y_axis),
                color=alt.Color("Parça:N", scale=alt.Scale(domain=["Ölçülen ev yükü", "Makine"], range=[BASE, BLUE]),
                                legend=alt.Legend(orient="bottom", title=None)),
                order=alt.Order("o:Q"),
                tooltip=[alt.Tooltip("hour:O", title="Saat"), "Parça:N", alt.Tooltip("kW:Q", format=".3f")],
            ).properties(height=230, width=260).facet(
                column=alt.Column("Plan:N", title=None, sort=[f"{lab} · {hhmm(s)}" for lab, s in plan_starts]))
            st.altair_chart(chart)

    export = app_logic.day_export(RES, view, revealed=reveal) if scenario is not None else None
    if export is not None:
        st.download_button(
            "Bu günün verisini indir (CSV)" + (" · ölçümler dahil" if reveal else " · yalnızca gece yarısı bilgisi"),
            export.to_csv(index=False).encode("utf-8"), file_name=f"gridpredict_{day}{'_acik' if reveal else ''}.csv",
            mime="text/csv", key="download_day")

# ================================================================== flexibility scenario
with tab_flex:
    st.subheader("Tek ev: akşam puantında makineyi ne zaman çalıştırmalı?")
    st.markdown(
        "Dağıtım şirketi çok zamanlı tarifenin **puant** döneminde (**17.00–22.00**) tüketimi azaltmak istiyor. "
        "1 kW'lık makine 2 saat çalışacak; hane 18.00–24.00 arasında seçim yapabilir, her zamanki başlangıç 18.00. "
        "EPİAŞ verisinde puant 12 ayın 12'sinde gece saatlerinden ortalama 4,3 GW daha yüklü; ama günün zirvesi "
        "mevsime göre değişiyor, "
        "bu yüzden gerçek uygulamada pencereyi şebekenin gün öncesi sinyali belirlemeli."
    )
    st.caption("Esneklik kuralı: tahmin edilen ev tepesi 18.00 planından yüksek olmayan başlangıçlar arasından "
               "puantta en az cihaz enerjisi kullananı seç. Her plan toplam 2 kWh kullanır.")
    fday = pred[pred["date"] == day].sort_values("hour")
    fc = fday["pred_random_forest"].to_numpy()
    st.markdown(f"**Seçili gün ({tr_date(day)}) · Random Forest, sabit akşam senaryosu**")
    if len(fc) != 24 or not np.isfinite(fc).all():
        st.info("Bu gün için tam Random Forest tahmini yok; esneklik önerisi verilmedi.")
    else:
        fplans = flexibility.plans(fc)
        selected = fplans["flexibility"]
        st.info(f"Esneklik önerisi: {hhmm(selected['start'])} · yoğun aralığın dışına taşınan cihaz enerjisi "
                f"{tr_num(selected['shifted_kwh'], 1)} kWh.")
        rows = []
        actual = fday["target_kw"].to_numpy()
        fresults = {}
        if reveal and np.isfinite(actual).all():
            fresults = {r["plan"]: r for r in flexibility.evaluate_day(fc, actual, day)}
        for key, plan in fplans.items():
            record = {"Seçenek": flexibility.LABELS[key], "Başlangıç": hhmm(plan["start"]),
                      "Taşınan enerji (kWh)": plan["shifted_kwh"],
                      "Tahmini tepe (kW)": plan["predicted_peak_kw"]}
            if fresults:
                record["Gerçekleşen tepe (kW)"] = fresults[key]["actual_peak_kw"]
            rows.append(record)
        st.dataframe(tr_table(pd.DataFrame(rows)), hide_index=True)
    st.divider()
    st.markdown(f"**Geriye dönük karşılaştırma — aynı {M['coverage']['complete_test_days']} tam test günü**")
    ft = M["flexibility_exploratory"]
    frows = []
    for key in flexibility.LABELS:
        res = ft["plans"][key]
        frows.append({"Seçenek": flexibility.LABELS[key],
                      "Taşınan cihaz enerjisi (kWh)": res["shifted_kwh"],
                      "Ort. ev tepesi düşüşü (kW)": res["mean_peak_improvement_kw"],
                      "Ev tepesi yükselen gün": res["days_worsened"]})
    st.dataframe(tr_table(pd.DataFrame(frows)), hide_index=True)
    a, b = ft["plans"]["flexibility"], ft["plans"]["timer"]
    c1, c2 = st.columns(2)
    c1.metric("Esneklik kuralıyla taşınan enerji", f"{tr_num(a['shifted_kwh'], 0)} kWh",
              f"Sabit saat: {tr_num(b['shifted_kwh'], 0)} kWh", delta_color="off", delta_arrow="off")
    c2.metric("Ev tepesi yükselen gün (esneklik)", str(a["days_worsened"]),
              f"Sabit saat: {b['days_worsened']} gün", delta_color="off", delta_arrow="off")
    st.caption("Ölçülen fark, kaydedilmiş hane yükü üzerinde cihaz eklenerek simüle edildi. Öneri ev tepesinin "
               "gerçekten yükselmeyeceğini garanti etmez. Her iki planın enerji tüketimi aynı; bu analiz "
               "karbon, fatura veya gerçek şebeke tepesindeki değişimi ölçmez. Puant, EPDK çok zamanlı tarifesinin 17.00–22.00 "
               "dönemidir.")

# ================================================================== tab 2: whole test period
with tab_period:
    tp, cov = M["test_period"], M["coverage"]
    st.markdown(f"Test dönemi **{tr_date(tp['first_date'], weekday=False)} – {tr_date(tp['last_date'], weekday=False)}**. "
                "Model bu dönemde hiç güncellenmedi ve hiçbir ayar bu döneme bakılarak seçilmedi.")
    a1, a2, a3 = st.columns(3)
    a1.metric("Takvim günü", cov["test_calendar_days"], "test döneminin tüm günleri", delta_color="off", delta_arrow="off")
    a2.metric("Tahmin edilebilen gün", cov["forecastable_test_days"],
              "24 saatin hepsi için geçmiş girdiler var", delta_color="off", delta_arrow="off")
    a3.metric("Puanlanabilen gün", cov["complete_test_days"], "ölçümler de tam: hata ve tepe hesaplanır",
              delta_color="off", delta_arrow="off")
    st.caption(f"{cov['insufficient_history_test_days']} günde bazı saatlerin geçmiş ölçümü eksik olduğu için tahmin "
               f"yapılamadı; bu günlerde demo her zamanki saati yedek karar olarak gösterir. "
               f"{cov['forecast_only_test_days']} günde tahmin var ama günün ölçümleri eksik; öneri gösterilir, puan "
               "verilmez. Yedek kararlar ve puanlanamayan günler hiçbir performans sonucuna girmez.")

    st.markdown("#### Tahmin ne kadar isabetli? (aynı saatlerde, aynı günlerde)")
    table = pd.read_csv(config.OUTPUT_DIR / "results_table.csv")
    st.dataframe(tr_table(table[table["Tür"] != "keşif"]), hide_index=True, width="stretch")
    b = M["bootstrap"]
    bm = b["mae_diff_random_forest_minus_same_hour_median_7d_kw"]
    bd = b["mae_diff_random_forest_minus_previous_day_kw"]
    st.markdown(
        f"- Random Forest, **dünün aynı saatine** göre hatayı yaklaşık %"
        f"{tr_num(100 * (1 - M['forecast']['random_forest']['mae_kw'] / M['forecast']['previous_day']['mae_kw']), 0)} "
        f"azalttı: fark {kw(bd['estimate'], 3)}, %95 güven aralığı [{tr_num(bd['ci95_low'], 3)}; {tr_num(bd['ci95_high'], 3)}].\n"
        f"- **Son 7 günün medyanı** neredeyse aynı hatayı verdi: Random Forest − medyan = {kw(bm['estimate'], 3)}, "
        f"aralık [{tr_num(bm['ci95_low'], 3)}; {tr_num(bm['ci95_high'], 3)}]. Bu hanede iki yöntem pratikte eşit.\n"
        "- 7 günlük ortalama ve medyan, test sonuçları bilindikten sonra eklenen **geriye dönük** kıyaslardır. "
        "Güven aralıkları günler yeniden örneklenerek (eşleştirilmiş, gün bazlı bootstrap) hesaplandı.")

    st.markdown("#### Saati değiştirmek ne sıklıkla işe yarardı?")
    if scenario is None:
        st.error(scenario_error)
    else:
        per = _period(method, policy, scenario.power_kw, scenario.duration_h, scenario.window_start,
                      scenario.window_end, scenario.fixed_start)
        opp = per["opportunity"]
        st.caption(f"Öneri kuralı: {config.POLICY_LABELS_TR[policy]} · yöntem: {config.METHOD_LABELS_TR[method]} · "
                   f"{'varsayılan senaryo' if is_default else 'özel senaryo'} · {len(per)} puanlanabilen gün. "
                   "'Fırsat': gerçekleşen yükle, her zamanki saatten daha düşük tepe veren en az bir izinli başlangıç "
                   "vardı. Bu bilgi yalnızca geriye dönük değerlendirmede kullanılır; tavsiyeye girmez.")
        groups = [(f"Fırsat olan günler (n = {int(opp.sum())})", per[opp]),
                  (f"Fırsat olmayan günler (n = {int((~opp).sum())})", per[~opp]),
                  (f"Saat değişikliği istenen günler (n = {int(per['moved'].sum())})", per[per["moved"]])]
        recs = []
        for g_label, g in groups:
            left = 0
            for key in ("improved", "unchanged", "worsened"):
                n = int((g["outcome"] == key).sum())
                recs.append({"Grup": g_label, "Sonuç": OUTCOME_TR[key], "Gün": n, "x0": left, "x1": left + n,
                             "mid": left + n / 2, "lab": str(n) if n else ""})
                left += n
        oc = pd.DataFrame(recs)
        order = [g for g, _ in groups]
        base = alt.Chart(oc).encode(y=alt.Y("Grup:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)))
        bars = base.mark_bar(stroke="white", strokeWidth=2).encode(
            x=alt.X("x0:Q", title="Gün sayısı"), x2="x1:Q",
            color=alt.Color("Sonuç:N", scale=alt.Scale(domain=list(OUTCOME_TR.values()), range=[GOOD, NEUTRAL, BAD]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Grup:N", "Sonuç:N", "Gün:Q"])
        labels = base.mark_text(color="white", fontWeight="bold").encode(x="mid:Q", text="lab:N")
        st.altair_chart(alt.layer(bars, labels).properties(height=alt.Step(44)), width="stretch")
        moved = per[per["moved"]]
        st.markdown(
            f"- **Fırsat olan {int(opp.sum())} günün** {iyelik_de(int((per[opp]['outcome'] == 'improved').sum()))} kural "
            "tepeyi gerçekten düşürdü.\n"
            f"- **Fırsat olmayan {int((~opp).sum())} günde** her zamanki saat zaten en iyisiydi (ya da eşitti); kural "
            f"{int((per[~opp]['outcome'] == 'unchanged').sum())} günde tepeyi değiştirmedi, "
            f"{int((per[~opp]['outcome'] == 'worsened').sum())} günde yükseltti. Fırsat olmayan bir günde saati "
            "değiştirmek ancak sonucu kötüleştirebilir.\n"
            f"- Kural {len(per)} günün **{iyelik_de(len(moved))}** evden saat değişikliği isterdi: "
            f"{int((moved['outcome'] == 'improved').sum())} istek tepeyi düşürdü, "
            f"{int((moved['outcome'] == 'unchanged').sum())} istek fark yaratmadı, "
            f"{int((moved['outcome'] == 'worsened').sum())} istek tepeyi yükseltti. Bunlar **simüle edilmiş** "
            "isteklerdir: veri kümesinde hanenin öneriyi kabul ya da reddettiğine dair bir kayıt yok.\n"
            f"- Ortalama tepe değişimi (her zamanki − öneri): {kw(per['improvement_kw'].mean(), 3)}.")

        st.markdown(f"**Gün takvimi**: her kare bir puanlanabilen test günü ({config.METHOD_LABELS_TR[method]}, "
                    f"{'hane kuralı' if policy == 'household' else 'yayımlanan kural'}).")
        cal = per.copy()
        dts = pd.to_datetime(cal["date"])
        cal["Hafta"] = (dts - pd.to_timedelta(dts.dt.day_of_week, unit="D")).dt.strftime("%Y-%m-%d")
        cal["Gün"] = [DAYS_TR_SHORT[d] for d in dts.dt.day_of_week]
        cal["Sonuç"] = cal["outcome"].map(OUTCOME_TR)
        cal["Tarih"] = [tr_date(d) for d in cal["date"]]
        cal["Önerilen"] = [hhmm(s) for s in cal["start"]]
        heat = alt.Chart(cal).mark_rect(stroke="white", strokeWidth=1.5).encode(
            x=alt.X("Hafta:O", title=None, axis=alt.Axis(
                labelAngle=0, labelOverlap=False, ticks=False,
                labelExpr="toNumber(slice(datum.value, 8, 10)) <= 7 ? ['Oca','Şub','Mar','Nis','May','Haz','Tem',"
                          "'Ağu','Eyl','Eki','Kas','Ara'][toNumber(slice(datum.value, 5, 7)) - 1] : ''")),
            y=alt.Y("Gün:O", sort=DAYS_TR_SHORT, title=None, axis=alt.Axis(labelOverlap=False, ticks=False)),
            color=alt.Color("Sonuç:N", scale=alt.Scale(domain=list(OUTCOME_TR.values()), range=[GOOD, NEUTRAL, BAD]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Tarih:N", "Sonuç:N", alt.Tooltip("improvement_kw:Q", title="Fark (kW)", format=".3f"),
                     alt.Tooltip("Önerilen:N", title="Önerilen saat")],
        ).properties(height=alt.Step(22))
        st.altair_chart(heat, width="stretch")
        st.caption("Boş kareler puanlanamayan günlerdir (tahmin ya da ölçüm eksik).")

    st.markdown("#### Akşam penceresi: tahmin basit bir zamanlayıcıdan iyi mi? (keşif)")
    et = M["evening_timer_exploratory"]["1.0"]
    ev = M["evening_window_exploratory"]["1.0"]
    pub = et["published"]
    st.dataframe(pd.DataFrame([
        {"Kıyas": f"Her zamanki saat {hhmm(et['usual_start'])}", "Nasıl seçildi": "Önceden: eve dönüş saati",
         "Ort. tepe düşüşü (kW)": tr_num(pub["vs_usual"]["mean_improvement_kw"], 3),
         "%95 güven aralığı": f"[{tr_num(pub['vs_usual']['ci95_low_kw'], 3)}; {tr_num(pub['vs_usual']['ci95_high_kw'], 3)}]",
         "Not": f"Holm düzeltmeli p = {tr_num(ev['p_holm'], 3)}"},
        {"Kıyas": f"Sabit zamanlayıcı {hhmm(et['timer_start'])}",
         "Nasıl seçildi": f"Yalnızca doğrulama döneminde ({et['validation_days']} gün) en düşük ortalama tepe",
         "Ort. tepe düşüşü (kW)": tr_num(pub["vs_timer"]["mean_improvement_kw"], 3),
         "%95 güven aralığı": f"[{tr_num(pub['vs_timer']['ci95_low_kw'], 3)}; {tr_num(pub['vs_timer']['ci95_high_kw'], 3)}]",
         "Not": "aralık sıfırı kapsıyor"},
    ]), hide_index=True, width="stretch")
    st.caption(f"1 kW × 2 saat, 18.00–24.00 penceresi, Random Forest, {et['n_test_days']} puanlanabilen test günü. "
               "Pozitif = tahmine dayalı öneri daha düşük tepe verdi. Akşam senaryosu ana sonuç görüldükten sonra "
               "denendiği için keşif amaçlıdır; Holm düzeltmeli p değeri yalnızca 18.00 karşılaştırmasına aittir.")

    st.markdown(f"#### Yayımlanan deneyin sabit şekilleri\n{PUBLISHED_LABEL}")
    g1, g2 = st.columns(2)
    g1.image(str(FIG / "schedule_summary.png"), width="stretch",
             caption="Yayımlanan kural: her zamanki 16.00'ya göre gün sonuçları ve ortalama tepe değişimi")
    g2.image(str(FIG / "peak_flattening.png"), width="stretch",
             caption="Neden? Random Forest günlük tepeleri sistematik olarak düşük tahmin ediyor")
    wf = M["walk_forward"]
    st.markdown(
        "**Sağlamlık kontrolleri (keşif amaçlı)**\n"
        f"- **Çeyreklik geriye dönük test (sabit derinlik):** {wf['n_folds']} çeyreğin her birinde model, o çeyrekten "
        f"önceki tüm veriyle yeniden eğitildi. RF {wf['folds_rf_beats_previous_day']}/{wf['n_folds']} çeyrekte dünün "
        f"aynı saatinden daha az hatalı; planlama kazancı yalnızca {wf['folds_rf_schedule_positive']}/{wf['n_folds']} "
        f"çeyrekte pozitif (havuzlanmış ortalama {kw(wf['pooled_schedule_improvement_rf_kw'], 3)}). Dikkat: ağaç "
        "derinliği, bazı erken çeyreklerden *sonraki* doğrulama döneminde seçildi; bu yüzden bu test geriye dönük bir "
        "kontroldür, gerçek zamanlı bir deneme değildir.\n"
        f"- **Tepeye duyarlı (quantile) tahmin:** doğrulamada q = {tr_num(M['quantile_scheduling']['selected_quantile'], 1)} "
        f"seçildi; testte {kw(M['quantile_scheduling']['test_mean_improvement_kw'], 3)} (anlamlı değil).")
    h1, h2 = st.columns(2)
    h1.image(str(FIG / "walk_forward.png"), width="stretch")
    h2.image(str(FIG / "window_comparison.png"), width="stretch")

# ================================================================== tab 3: leakage explainer
with tab_leak:
    st.subheader("Bir tahmin hangi bilgiyi kullanıyor?")
    st.markdown("Hedef gün **D**'nin 24 saati, **D günü 00.00'da** birlikte tahmin edilir. Bir saat seçin: "
                "grafikte o saatin tahmininde kullanılan geçmiş ölçümler işaretlenir. Hepsi gece yarısından önce.")
    target_hour = st.slider("Tahmin edilen saat", 0, 23, 19, format="%d.00", key="target_hour")
    d0 = pd.Timestamp(day)
    span = CONTEXT[(CONTEXT.index >= d0 - pd.Timedelta(days=7)) & (CONTEXT.index < d0 + pd.Timedelta(days=1))]
    hist = span[span.index < d0].rename("kW").reset_index()
    layers = [alt.Chart(hist).mark_line(color="#9ec5f4", strokeWidth=1.6).encode(
        x=alt.X("timestamp:T", title=None, axis=alt.Axis(format="%d.%m %H.%M", labelAngle=0, tickCount=8)),
        y=alt.Y("kW:Q", title="Ortalama güç (kW)", axis=y_axis))]
    if reveal:
        fut = span[span.index >= d0].rename("kW").reset_index()
        layers.append(alt.Chart(fut).mark_line(color=INK, strokeDash=[4, 3], strokeWidth=1.6).encode(
            x="timestamp:T", y="kW:Q"))
    target_ts = d0 + pd.Timedelta(hours=target_hour)
    sources = []
    for k in range(1, 8):
        ts = target_ts - pd.Timedelta(hours=24 * k)
        role = "24 saat önce" if k == 1 else ("168 saat önce" if k == 7 else "7 günlük ortalama/medyana giren")
        sources.append({"timestamp": ts, "kW": CONTEXT.get(ts, np.nan), "Rol": role})
    src = pd.DataFrame(sources)
    layers.append(alt.Chart(src.dropna()).mark_point(filled=True, size=140).encode(
        x="timestamp:T", y="kW:Q",
        color=alt.Color("Rol:N", scale=alt.Scale(domain=["24 saat önce", "168 saat önce", "7 günlük ortalama/medyana giren"],
                                                 range=[ORANGE, AQUA, BLUE]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("timestamp:T", format="%d.%m.%Y %H.%M", title="Zaman"),
                 alt.Tooltip("kW:Q", format=".3f"), "Rol:N"]))
    marks = pd.DataFrame({"timestamp": [d0, target_ts], "Etiket": ["00.00 · tahmin anı", "Tahmin edilen saat"]})
    layers.append(alt.Chart(marks.iloc[[0]]).mark_rule(color="#b07a00", strokeWidth=2.5).encode(x="timestamp:T"))
    layers.append(alt.Chart(marks.iloc[[1]]).mark_rule(color=MUTED, strokeDash=[2, 2]).encode(x="timestamp:T"))
    layers.append(alt.Chart(marks.iloc[[0]]).mark_text(align="right", dx=-6, baseline="top", fontWeight="bold",
                                                       color="#6b4a00").encode(x="timestamp:T", y=alt.value(4),
                                                                               text="Etiket:N"))
    layers.append(alt.Chart(marks.iloc[[1]]).mark_text(align="left", dx=6, baseline="top", color=MUTED).encode(
        x="timestamp:T", y=alt.value(4), text="Etiket:N"))
    st.altair_chart(alt.layer(*layers).properties(height=320), width="stretch")
    row = pred[(pred["date"] == day) & (pred["hour"] == target_hour)].iloc[0]
    valid_src = src["kW"].dropna()
    enough = len(valid_src) >= config.MEAN7_MIN_VALID
    recomputed = valid_src.mean() if enough else np.nan
    recomputed_median = valid_src.median() if enough else np.nan
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("24 saat önce (girdi)", kw(row["lag_24h"], 3),
              f"{tr_date(str((target_ts - pd.Timedelta(days=1)).date()), short=True)} {hhmm(target_hour)}",
              delta_color="off", delta_arrow="off")
    f2.metric("168 saat önce (girdi)", kw(row["lag_168h"], 3),
              f"{tr_date(str((target_ts - pd.Timedelta(days=7)).date()), short=True)} {hhmm(target_hour)}",
              delta_color="off", delta_arrow="off")
    f3.metric("Son 7 gün aynı saat ort. (girdi)", kw(row["mean_same_hour_7d"], 3),
              f"grafikten yeniden hesap: {tr_num(recomputed, 3) if enough else 'yetersiz veri'}",
              delta_color="off", delta_arrow="off")
    f4.metric("Son 7 gün aynı saat medyanı", kw(row["median_same_hour_7d"], 3),
              f"grafikten yeniden hesap: {tr_num(recomputed_median, 3) if enough else 'yetersiz veri'}",
              delta_color="off", delta_arrow="off")
    st.caption(f"Örnek: {hhmm(target_hour)} tahmin edilirken aynı günün {hhmm(max(target_hour - 1, 0))} ölçümü "
               "kullanılamaz; çünkü bütün gün gece yarısı tahmin edildi. Son 7 günden en az 4 geçerli değer yoksa "
               "ortalama ve medyan hesaplanmaz.")

    st.markdown("**Gerçek veri üzerinde otomatik doğrulama** (`.venv/bin/python -m gridpredict verify`)")
    checks = pd.DataFrame(CHECKS["checks"])
    checks["Sonuç"] = np.where(checks["passed"], "✓ Geçti", "✗ Kaldı")
    st.dataframe(checks[["Sonuç", "check", "evidence"]].rename(columns={"check": "Kontrol", "evidence": "Kanıt"}),
                 hide_index=True, width="stretch")

# ================================================================== tab 4: data & method
with tab_data:
    raw, hr = QUALITY["raw"], QUALITY["hourly"]
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Dakika satırı", f"{raw['raw_rows']:,}".replace(",", "."))
    q2.metric("Eksik ('?') satır", f"{raw['rows_with_missing_marker']:,}".replace(",", "."))
    q3.metric("Geçerli saat (60/60)", f"{hr['valid_hourly_targets']:,}".replace(",", "."),
              f"%{tr_num(100 * hr['valid_hourly_targets'] / hr['hours_on_index'], 1)}", delta_color="off", delta_arrow="off")
    q4.metric("24 saati tam gün", f"{hr['days_with_24_valid_hours']:,}".replace(",", "."))
    st.markdown(
        "- Hedef: saatlik ortalama aktif güç (kW). Bir saat yalnızca 60 farklı geçerli dakikayla geçerli; geçersiz "
        "saatler indekste boş kalır, böylece 24 saat kaydırma her zaman tam 24 saat demektir.\n"
        f"- Saatlik ortalama kısa sıçramaları gizler: en yüksek dakika {kw(hr['max_minute_power_kw'])}, en yüksek "
        f"saatlik ortalama {kw(hr['max_hourly_power_kw'])}.\n"
        "- Random Forest girdileri: saat, haftanın günü, ay, 24 ve 168 saat önceki değer, son 7 günün aynı saat "
        "ortalaması (en az 4/7 geçerli değer).\n"
        f"- Random Forest: 100 ağaç, sabit tohum; derinlik doğrulamada seçildi ({M['selected_depth']}).\n"
        "- Kıyaslar: dünün aynı saati ve geçen haftanın aynı saati (önceden ilan edildi); son 7 günün aynı saat "
        "ortalaması ve medyanı (test sonuçları bilindikten sonra eklendi).\n"
        "- Mavi bant: doğrulama hatalarından saat saat kurulan, %80 kapsamayı hedefleyen ampirik bir hata bandı; "
        f"testte gerçekleşen kapsama %{tr_num(100 * M['interval']['empirical_test_coverage'], 1)}. Biçimsel bir garanti "
        "taşımaz.\n"
        "- Öneri kuralları: yayımlanan deney eşitlikte en erken saati seçer (sonuçlar yeniden üretilebilsin diye "
        "korundu); hane kuralı eşitlikte her zamanki saati korur.")
    v1, v2 = st.columns(2)
    v1.image(str(FIG / "data_coverage.png"), width="stretch")
    v2.image(str(FIG / "feature_importance.png"), width="stretch")
    v3, v4 = st.columns(2)
    v3.image(str(FIG / "mae_by_hour.png"), width="stretch")
    v4.image(str(FIG / "average_profile.png"), width="stretch")

# ================================================================== tab 5: your own meter file
with tab_own:
    st.subheader("Kendi verinle dene")
    st.markdown("Bir hanenin **saatlik** sayaç verisini yükleyin; GridPredict yalnızca seçilen gece yarısından önceki "
                "ölçümlerle ertesi günün 24 saatini tahmin eder ve aynı hane kuralıyla bir tavsiye üretir. Tahmin, "
                "çalışmadaki taşınabilir yöntemdir: **son 7 günün aynı saatinin medyanı** (her saat için en az 4 geçerli "
                "değer).")
    with st.expander("Dosya biçimi ve saat kuralı", expanded=False):
        st.markdown(
            "- Başlık satırı: `timestamp,power_kw`\n"
            "- `timestamp`: yerel saat, `YYYY-AA-GG SS:DD`, saat başı. Her satır **o saatten başlayan 60 dakikadır**: "
            "`2026-11-21 14:00` → 14.00–15.00.\n"
            "- `power_kw`: o saatin ortalama gücü (kW). Watt değil. Saatlik veride kWh ile sayıca aynıdır.\n"
            "- Eksik saat: satırı yazmayın ya da hücreyi boş bırakın; doldurulmaz.\n"
            "- Her saat bir kez. Saat dilimi eki (`+03:00`) yok; 23/25 saatlik yaz saati günleri desteklenmez.\n"
            "- Ayraç `,` ve ondalık nokta ya da ayraç `;` ve ondalık virgül.")
    st.download_button("Biçim örneğini indir (SENTETİK, gerçek hane değil)", own_data.sample_text().encode("utf-8"),
                       file_name="ornek_sayac_verisi_SENTETIK.csv", mime="text/csv", key="own_sample_download")
    use_sample = st.checkbox("Sentetik biçim örneğiyle dene", value=False, key="own_sample")
    st.warning("Çevrim içi demoda örnek veriyi kullanın. Gerçek sayaç CSV’lerini yalnızca bilgisayarınızda "
               "çalıştırdığınız GridPredict’e yükleyin. Çevrim içi yüklemelerde dosya Streamlit sunucusuna iletilir.")
    st.markdown(UPLOADER_TR_CSS, unsafe_allow_html=True)
    upload = st.file_uploader("Saatlik sayaç CSV'si", type=["csv"], key="own_file",
                              help="Dosya, uygulamanın çalıştığı bilgisayarın Python belleğinde işlenir.")
    st.caption("GridPredict yüklenen dosyayı Python oturumunun belleğinde işler. Uygulama dosyayı diske kaydetmez "
               "ve raporlara veya teslim paketine eklemez.")
    raw = upload.getvalue() if upload is not None else (own_data.sample_text() if use_sample else None)
    if raw is None:
        st.info("Bir dosya yükleyin ya da sentetik örneği seçin.")
    else:
        if upload is None:
            st.warning("**Sentetik örnek:** bu veri gerçek bir haneye ait değil; yalnızca biçimi göstermek için "
                       "rastgele üretildi.")
        try:
            series, rep_own = own_data.parse_meter_csv(raw)
        except own_data.MeterDataError as exc:
            st.error(f"Dosya kullanılamadı: {exc}")
        else:
            o1, o2, o3 = st.columns(3)
            dmy = lambda t: pd.Timestamp(t).strftime("%d.%m.%Y")  # noqa: E731
            o1.metric("İlk ölçüm", dmy(rep_own["first_timestamp"]), f"son ölçüm {dmy(rep_own['last_timestamp'])}",
                      delta_color="off", delta_arrow="off")
            o2.metric("Geçerli saat", rep_own["valid_hours"], f"{rep_own['calendar_days']} takvim günü",
                      delta_color="off", delta_arrow="off")
            o3.metric("Eksik saat", rep_own["missing_hours"], "doldurulmadı", delta_color="off", delta_arrow="off")
            dates = own_data.forecast_dates(series)
            own_day = st.selectbox("Tahmin edilecek gün (gece yarısı tahmini)", dates, index=len(dates) - 1,
                                   key="own_date", format_func=lambda d: tr_date(d),
                                   help="Varsayılan: son ölçümden sonraki gün, yani 'yarın'.")
            if scenario is None:
                st.error(scenario_error)
            else:
                adv = own_data.advice_for(series, own_day, scenario)
                if adv["complete"]:
                    ev = flexibility.plans(adv["forecast_kw"])["flexibility"]
                    ev_text = ("Akşam puantı (ana senaryo, makine 18.00–24.00, her zamanki saat 18.00): bugün her zamanki "
                               "saatiniz uygun; kaydırmak evin tahmini en yüksek saatlik tüketimini artırıyor."
                               if ev["start"] == 18 else
                               f"Akşam puantı (ana senaryo, makine 18.00–24.00, her zamanki saat 18.00): makineyi "
                               f"{saat_de(ev['start'])} başlatın; puanttan {tr_num(ev['shifted_kwh'], 0)} kWh çıkar, evin "
                               "tahmini en yüksek saatlik tüketimi artmaz.")
                    st.success("**Doğrulanmamış tahmin, yüklenen hane için:** " + ev_text)
                    st.info("Kenar çubuğundaki cihaz senaryosu için (varsayılan: gündüz, 10.00–18.00): "
                            + adv["advice_text"])
                else:
                    st.info("**Doğrulanmamış tahmin, yüklenen hane için:** " + adv["advice_text"])
                if adv["fallback_reason"]:
                    st.warning(adv["fallback_reason"])
                st.caption("Bu tahminin bu hane için doğruluğu ölçülmedi. Yöntem Fransa'daki hanede geliştirildi ve "
                           "Almanya'daki 6 evde ayarlanmadan sınandı; yüklenen evde ayrıca doğrulanması gerekir.")
                hist = series[(series.index >= own_day - pd.Timedelta(days=7)) & (series.index < own_day)]
                h_frame = pd.DataFrame({"t": hist.index, "kW": hist.to_numpy(), "Seri": "Geçmiş ölçüm (7 gün)"})
                f_frame = pd.DataFrame({"t": own_day + pd.to_timedelta(adv["hours"], unit="h"),
                                        "kW": adv["forecast_kw"], "Seri": "Tahmin: 7 gün medyanı"})
                own_long = pd.concat([h_frame, f_frame]).dropna()
                own_chart = alt.Chart(own_long).mark_line(point=alt.OverlayMarkDef(size=14)).encode(
                    x=alt.X("t:T", title=None, axis=alt.Axis(format="%d.%m %H.%M", labelAngle=0, tickCount=8)),
                    y=alt.Y("kW:Q", title="Ortalama güç (kW)", axis=y_axis),
                    color=alt.Color("Seri:N", scale=alt.Scale(domain=["Geçmiş ölçüm (7 gün)", "Tahmin: 7 gün medyanı"],
                                                              range=["#9ec5f4", AQUA]),
                                    legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=[alt.Tooltip("t:T", format="%d.%m.%Y %H.%M", title="Saat"),
                             alt.Tooltip("kW:Q", format=".3f"), "Seri:N"])
                st.altair_chart(own_chart.properties(height=280), width="stretch")
                if adv["forecast_peaks_by_start"]:
                    st.caption("Kenar çubuğundaki cihaz senaryosu için başlangıç saatine göre tahmini günlük tepe:")
                    st.dataframe(tr_table(pd.DataFrame({
                        "Başlangıç": [hhmm(x) for x in adv["forecast_peaks_by_start"]],
                        "Tahmini günlük tepe (kW)": list(adv["forecast_peaks_by_start"].values()),
                        "Plan": ["Her zamanki saat" if x == scenario.fixed_start else
                                 ("GridPredict önerisi" if x == adv["recommended_start"] else "")
                                 for x in adv["forecast_peaks_by_start"]]})), hide_index=True)

st.divider()
st.caption("Veri: Hebrail, G. & Berard, A. (2006). Individual Household Electric Power Consumption. UCI Machine "
           "Learning Repository, https://doi.org/10.24432/C58K54 (CC BY 4.0). "
           "Cihaz planı bir simülasyondur: hanede fiziksel bir değişiklik ölçülmedi; enerji tasarrufu ve karbon "
           "azaltımı iddia edilmez. Fatura için yalnızca EPDK tarifesiyle örnek hesap verilir (ölçülmüş tasarruf "
           "değil). Günlük tepe ve puant dışına kaydırılan cihaz enerjisi simüle edilir.")
