"""Central configuration for GridPredict.

Every constant that affects a published number lives here, so a reviewer can
see all design choices in one place. Change a value here, rerun
``python -m gridpredict run`` and every output, figure and slide is rebuilt.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
SUBMISSION_DIR = ROOT / "submission"

RAW_ZIP = RAW_DIR / "uci_household_power.zip"
RAW_MEMBER = "household_power_consumption.txt"
HOURLY_FILE = PROCESSED_DIR / "hourly.csv"

# Official UCI download routes, tried in order.
DATA_URLS = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/"
    "household_power_consumption.zip",
)
# SHA-256 of the archive downloaded from the first URL on 2026-11-30.
EXPECTED_SHA256 = "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"

DATASET_CITATION = (
    "Hebrail, G. & Berard, A. (2006). Individual Household Electric Power "
    "Consumption [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C58K54"
)
DATASET_LICENSE = "CC BY 4.0"

# ---------------------------------------------------------------- data rules
MINUTES_PER_HOUR = 60          # an hourly target needs 60 distinct valid minutes
MEAN7_MIN_VALID = 4            # 7-day same-hour mean needs >= 4 of 7 valid days

# ---------------------------------------------------------------- split
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15     # the remaining ~15 % is the untouched test period

# ---------------------------------------------------------------- models
SEED = 42
N_TREES = 100
CANDIDATE_DEPTHS = (8, 16)
REFIT_ON_TRAIN_PLUS_VALIDATION = True

FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "lag_24h",
    "lag_168h",
    "mean_same_hour_7d",
]
# Exploratory extension (reported separately, never replaces the main result).
EXTENDED_FEATURES = FEATURES + [
    "is_holiday",
    "prev_day_mean",
    "last_known_kw",
]

METHODS = ("previous_day", "previous_week", "random_forest")
# Retrospective benchmarks added in v1.2 after an external review, *after* the
# test results were known. They need no training: the mean / median of the
# same clock hour over the 7 days before the forecast midnight (>= 4 of 7
# valid). They are reported beside the pre-declared methods, never instead.
BENCHMARKS = ("same_hour_mean_7d", "same_hour_median_7d")
METHOD_LABELS_TR = {
    "previous_day": "Dünün aynı saati",
    "previous_week": "Geçen haftanın aynı saati",
    "same_hour_mean_7d": "Son 7 gün ortalaması",
    "same_hour_median_7d": "Son 7 gün medyanı",
    "random_forest": "Random Forest",
    "random_forest_plus": "Random Forest+ (keşif)",
    "oracle": "Gerçeği bilen kural (üst sınır)",
}
METHOD_KIND_TR = {
    "previous_day": "önceden ilan edilen taban",
    "previous_week": "önceden ilan edilen taban",
    "random_forest": "önceden ilan edilen ana model",
    "same_hour_mean_7d": "geriye dönük kıyas (v1.2)",
    "same_hour_median_7d": "geriye dönük kıyas (v1.2)",
    "random_forest_plus": "keşif",
}

# ---------------------------------------------------------------- advice policies
# "published": the pre-declared experiment. Lowest forecast peak; ties go to
#   the earliest start. Kept unchanged so v1.0/v1.1 numbers stay reproducible.
# "household": what a resident is told. Same forecast and tolerance, but when
#   the usual start ties for the lowest forecast peak, keep the usual start
#   (the zero-threshold rule) - never ask someone to move for nothing.
POLICIES = ("household", "published")
DEFAULT_POLICY = "household"
POLICY_LABELS_TR = {
    "household": "Hane kuralı: eşitlikte her zamanki saat",
    "published": "Yayımlanan deney: eşitlikte en erken saat",
}
PRIMARY_METHOD = "random_forest"   # declared before looking at test results

# ---------------------------------------------------------------- evaluation
TIE_TOLERANCE_KW = 1e-6        # |difference| <= this counts as a tie / "unchanged"
PEAK_HIT_WINDOW_H = 1          # predicted peak within +-1 clock hour = hit
N_BOOTSTRAP = 2000
INTERVAL_LEVEL = 0.80          # target coverage of the empirical hourly error band


# Evening window (exploratory): the fixed "timer" start is chosen on the
# validation period only, as the start with the lowest mean realised peak.
EVENING_WINDOW = (18, 24)

# ---------------------------------------------------------------- appliance
@dataclass(frozen=True)
class ApplianceScenario:
    """A flexible appliance that runs at constant power for whole hours.

    ``window_end`` is the hour by which the appliance must have *finished*,
    so the latest valid start is ``window_end - duration_h``.
    """

    power_kw: float = 1.0
    duration_h: int = 2
    window_start: int = 10
    window_end: int = 18
    fixed_start: int = 16

    def __post_init__(self) -> None:
        if self.duration_h < 1:
            raise ValueError("duration_h must be at least 1 hour")
        if not 0 <= self.window_start < self.window_end <= 24:
            raise ValueError("window must satisfy 0 <= start < end <= 24")
        if self.window_end - self.window_start < self.duration_h:
            raise ValueError("appliance does not fit inside the window")
        if self.power_kw <= 0:
            raise ValueError("power_kw must be positive")

    @property
    def valid_starts(self) -> list[int]:
        return list(range(self.window_start, self.window_end - self.duration_h + 1))

    @property
    def energy_kwh(self) -> float:
        return self.power_kw * self.duration_h

    def fixed_start_is_valid(self) -> bool:
        return self.fixed_start in self.valid_starts


DEFAULT_SCENARIO = ApplianceScenario()
