"""تنزيل القوائم المالية من موقع تداول السعودية.

القائمة (manifest) تُجمع من صفحة كل شركة في الموقع، تبويب «القوائم المالية والتقارير».
كل ملف اسمه بالشكل: <معرّف>_0_<تاريخ النشر>_<الوقت>_<En|Ar>.pdf
فتاريخ النشر الفعلي مأخوذ من اسم الملف نفسه، وهذا ما نعتمد عليه في منع تسرّب المستقبل.

البيانات الخام لا تُرفع للمستودع (data/raw مستثنى)، التزامًا بشروط موافقة تداول.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from bayan.config import RAW, INTERIM

BASE_URL = "https://www.saudiexchange.sa/Resources/fsPdf/"
TADAWUL_RAW = RAW / "tadawul"
MANIFEST = TADAWUL_RAW / "manifest.json"
FILINGS_CSV = INTERIM / "filings.csv"

PERIODS = {"Annual": ("annual", None), "Q1": ("quarter", 1), "Q2": ("quarter", 2),
           "Q3": ("quarter", 3), "Q4": ("quarter", 4), "Board Report": ("board_report", None)}

_NAME = re.compile(r"^(?P<id>\d+)_\d+_(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{2}-\d{2}-\d{2})_(?P<lang>En|Ar)\.pdf$")


@dataclass(frozen=True)
class Filing:
    ticker: str
    kind: str              # annual | quarter | board_report
    fiscal_year: int
    fiscal_quarter: int | None
    published_at: str      # YYYY-MM-DD من اسم الملف
    file_en: str
    file_ar: str


def parse_filename(name: str) -> dict:
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"اسم ملف غير متوقع: {name}")
    return m.groupdict()


def parse_table(ticker: str, table: dict) -> list[Filing]:
    """يحوّل جدول صفحة الشركة إلى قائمة ملفات.

    العناوين فيها السنوات المالية بالترتيب، وكل صف: التسمية ثم خلية لكل سنة.
    الصفوف المكررة بلا روابط (نسخ مخفية في الصفحة) تُهمل.
    """
    years = [int(h) for h in table["head"] if re.fullmatch(r"\d{4}", h)]
    out: list[Filing] = []
    seen: set[str] = set()
    for row in table["rows"]:
        label, cells = row[0], row[1:]
        if label not in PERIODS:
            continue
        kind, q = PERIODS[label]
        for year, cell in zip(years, cells):
            if not cell or not str(cell).endswith(".pdf") or cell in seen:
                continue
            seen.add(cell)
            meta = parse_filename(cell)
            en = cell if meta["lang"] == "En" else cell[: -len("Ar.pdf")] + "En.pdf"
            ar = en[: -len("En.pdf")] + "Ar.pdf"
            out.append(Filing(ticker, kind, year, q, meta["date"], en, ar))
    return out


def load_filings(manifest_path: Path = MANIFEST) -> pd.DataFrame:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = [asdict(f) for t, table in manifest.items() if isinstance(table, dict)
            for f in parse_table(t, table)]
    df = pd.DataFrame(rows)
    return df.sort_values(["ticker", "published_at"]).reset_index(drop=True)


def download(df: pd.DataFrame, dest: Path = TADAWUL_RAW, delay: float = 1.0,
             kinds: tuple[str, ...] = ("annual", "quarter")) -> pd.DataFrame:
    """ينزّل النسختين العربية والإنجليزية، ويتخطى الموجود. يرجع حالة كل ملف."""
    status = []
    for rec in df[df["kind"].isin(kinds)].itertuples():
        for lang, name in (("ar", rec.file_ar), ("en", rec.file_en)):
            path = dest / rec.ticker / name
            if path.exists() and path.stat().st_size > 0:
                status.append((name, lang, "exists", str(path)))
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(BASE_URL + name, headers={"User-Agent": "Mozilla/5.0 bayan-research"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if not data.startswith(b"%PDF"):
                    raise ValueError("ليس PDF")
                path.write_bytes(data)
                status.append((name, lang, "ok", str(path)))
            except Exception as e:  # noqa: BLE001
                status.append((name, lang, f"error: {e}", ""))
            time.sleep(delay)
    return pd.DataFrame(status, columns=["file", "lang", "status", "path"])


def collect_downloads(src: Path = Path.home() / "Downloads", dest: Path = TADAWUL_RAW) -> int:
    """ينقل ملفات المتصفح المسمّاة bayan__<رمز>__<اسم الملف> إلى dest/<رمز>/.

    الموقع يرفض التنزيل المباشر من خارج المتصفح (403)، فالتنزيل يتم من المتصفح
    ثم تُنقل الملفات هنا. الملف الذي لا يبدأ بـ %PDF يُترك مكانه.
    """
    moved = 0
    # دفعات zip: كل عنصر بالشكل <رمز>/<اسم الملف>
    for z in sorted(src.glob("bayan_batch_*.zip")):
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                ticker, _, name = info.filename.partition("/")
                data = zf.read(info)
                if not ticker.isdigit() or not _NAME.match(name) or data[:4] != b"%PDF":
                    continue
                target = dest / ticker / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                moved += 1
        z.unlink()
    for f in sorted(src.glob("bayan__*__*.pdf")):
        _, ticker, name = f.name.split("__", 2)
        if not _NAME.match(name) or not f.read_bytes()[:4] == b"%PDF":
            continue
        target = dest / ticker / name
        target.parent.mkdir(parents=True, exist_ok=True)
        f.replace(target)
        moved += 1
    return moved


def status(df: pd.DataFrame, dest: Path = TADAWUL_RAW,
           kinds: tuple[str, ...] = ("annual", "quarter")) -> pd.DataFrame:
    """حالة كل ملف متوقع: موجود أو ناقص."""
    rows = []
    for rec in df[df["kind"].isin(kinds)].itertuples():
        for lang, name in (("ar", rec.file_ar), ("en", rec.file_en)):
            path = dest / rec.ticker / name
            ok = path.exists() and path.stat().st_size > 0
            rows.append((rec.ticker, name, lang, "ok" if ok else "missing"))
    return pd.DataFrame(rows, columns=["ticker", "file", "lang", "status"])


def main() -> None:
    df = load_filings()
    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_csv(FILINGS_CSV, index=False)
    print("نُقل:", collect_downloads())
    st = status(df)
    st.to_csv(INTERIM / "download_status.csv", index=False)
    print(st["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
