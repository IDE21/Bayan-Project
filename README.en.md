<p align="center"><img src="brand/logo/png/bayan-logo-horizontal.png" alt="Bayan" width="360"></p>

<p align="center"><a href="README.md">العربية</a> · <strong>English</strong></p>

# Bayan

Bayan reads the financial reports of Saudi listed companies, forecasts the direction of next-quarter earnings, and explains each forecast with the figures and sentences in the report that drove it.

Bayan is an explained early-warning and decision-support tool, not investment advice.

**[Bayan in two minutes](https://ide21.github.io/Bayan-Project/reports/showcase_en.html)**: a short page with the results and an interactive explanation demo · [Extraction and model report](https://ide21.github.io/Bayan-Project/reports/extraction_report_en.html) · PDF: [showcase](reports/pdf/bayan-showcase-en.pdf), [report](reports/pdf/bayan-report-en.pdf)

[![tests](https://github.com/IDE21/Bayan-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/IDE21/Bayan-Project/actions/workflows/ci.yml)

## Why

Saudi companies publish thousands of quarterly reports as PDFs, and most of their statements are scanned images rather than text. Reading them by hand is slow, and off-the-shelf tools extract little: Camelot found total assets in only 15% of a test sample, because 62.5% of balance sheets are images. Bayan reads the statements with OCR and checks every figure before it is used.

## How it works

1. **Download:** quarterly and annual reports from Saudi Exchange (Tadawul).
2. **Read:** the PDF text layer when present, otherwise Tesseract, then EasyOCR.
3. **Extract:** locate the balance sheet and income statement, then pick the core lines: total assets, equity, revenue, net income and earnings per share.
4. **Verify:** three checks inside each report (the balance sheet balances; net income = owners' share + non-controlling interest; EPS sign and size), plus a fourth across reports: each report's comparative column must match what the company published earlier, unless it restated.
5. **Model:** forecast next-quarter earnings direction with a strict walk-forward split.
6. **Explain:** link each forecast to the figures and sentences that moved it.

## Results so far

Extraction is measured on companies the code never saw while being fixed. Each sample was drawn at random within each sector, about 18 companies and 340 reports each:

| Metric | Result |
| --- | --- |
| Reports passing all three checks automatically | 78.5% to 83.4% across three samples the fixes were not built on |
| "Clean" reports that also pass the comparative check | 67.6% to 72.4% |
| Target | 85% |

The model on 134 companies reached an AUC of 0.722 against 0.704 for persistence, and the confidence interval of the difference (−0.010 to +0.044) includes zero. It wins in cyclical sectors and trails in stable ones. We tested Arabic text twice, from the financial statements and from the board report, and it added nothing beyond the numbers (AUC difference between −0.001 and +0.001), so the text gate is closed and the model stays numbers-only.

The locked test set was then opened once: the last four quarters, 483 examples. On the original target the gain over persistence stayed at +0.021, with an interval that includes zero. On the pre-registered large-decline target (more than 20%), XGBoost reached 0.762 against 0.715, a gain of +0.047 with an interval of +0.005 to +0.085: the first result that excludes zero, but only just, and it needs confirming on new quarters. Details in the [model test](reports/market_model.md) (Arabic).

Details in the [extraction report](reports/pilot.md) (Arabic).

## Plan

16 weeks, 23 November 2026 to 12 March 2027:

1. **Clean data:** an insurance-report reader, a manual audit, a fifth random sample, and an exclusion-bias test.
2. **Market-wide extraction:** about 200 companies, 2022 to 2026, with a quality log and a coverage dashboard.
3. **Model proof:** baselines and richer features. The Arabic text gate closed on 4 December 2026: text added no signal beyond the numbers, so the model uses numbers only.
4. **Explanation:** extraction from the Arabic reports, and SHAP explanations for each forecast.
5. **Showcase:** a project page and a live demo on aggregated data.

## Data and licensing

Saudi Exchange approved the use of disclosure and financial-statement data, and publication of results, for non-commercial purposes. **Raw and extracted data are not published in this repository**; only code, percentages and aggregate results are.

## Running

Requires [uv](https://docs.astral.sh/uv/) and [Tesseract](https://github.com/tesseract-ocr/tesseract):

```bash
uv sync --extra ml --extra ocr
```

```bash
uv run pytest
```

```bash
uv run python -m bayan.extract.fields holdout3
```

```bash
uv run python -m bayan.extract.pilot holdout3
```

The last two need the reports locally in `data/raw/tadawul/`, which are not in the repository.

### Running without Tadawul data

A synthetic sample creates 24 fictional companies, writes 528 PDF reports for them, and runs every step: extraction and checks, the quarterly panel and target, features, walk-forward validation, and explanations. It takes about 10 seconds, and every figure is made up and represents no company:

```bash
uv run python -m bayan.synthetic
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/bayan/ingest` | Report listing and download from Tadawul |
| `src/bayan/extract` | Reading, extraction, checks and quality measurement |
| `src/bayan/features` · `models` | Features and the walk-forward model |
| `tests` | Extraction and check tests |
| `reports` | Result reports |
| `docs` | Project plan and work plan |
| `brand` | Identity: logo, colors and fonts |

## Documents

- [Project plan](docs/project-plan.md) (Arabic)
- [Detailed work plan](docs/work-plan.md) (Arabic)
- [Brand guide](brand/README.md)
