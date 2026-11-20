"""Project-wide settings fixed before any data is seen (see reports/target.md)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
COMPANIES_CSV = ROOT / "config" / "companies.csv"

# Target: net profit of the next quarter vs the same quarter one year earlier.
# Positive class when growth exceeds this threshold. Proposed, pending confirmation.
TARGET_METRIC = "net_profit"
TARGET_THRESHOLD = 0.05

# The last N quarters are held out as the test set and opened once, in phase 4.
TEST_QUARTERS = 4
