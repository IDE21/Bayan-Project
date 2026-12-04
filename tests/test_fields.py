from bayan.extract.fields import (Page, Row, Word, _norm, build_rows, checks, detect_unit,
                                  parse_number, pick_eps, pick_net_income)


def test_parse_number():
    assert parse_number("(4,066,106)") == -4066106
    assert parse_number("1,075,635,852") == 1075635852
    assert parse_number("1.10") == 1.10
    assert parse_number("(0.58)") == -0.58
    assert parse_number("1.075.635.852") == 1075635852  # OCR قرأ الفواصل نقاطًا
    assert parse_number("Sales") is None


def _line(y, label, nums, note=None):
    """صف بتسمية يسارًا، ورقم إيضاح اختياري، وأرقام في أعمدة حافتها اليمنى 600 و800."""
    ws = [Word(label, 50, 50 + 8 * len(label), y)]
    if note:
        ws.append(Word(note, 400, 420, y))
    for x1, n in zip((600, 800), nums):
        ws.append(Word(n, x1 - 80, x1, y))
    return ws


def test_build_rows_drops_note_and_keeps_current_first():
    words = (_line(100, "Sales", ["10,980,503", "14,401,618"], note="4")
             + _line(130, "Cost", ["(11,108,108)", "(12,921,355)"])
             + _line(160, "Net", ["(964,109)", "724,763"])
             + _line(190, "EPS", ["(0.58)", "0.63"], note="5"))
    rows = build_rows(words, 1000, 1)
    assert rows[0].values == [10980503, 14401618]
    assert rows[-1].values == [-0.58, 0.63]  # رقم الإيضاح 5 لا يقع في عمود


def test_build_rows_splits_side_by_side_panels():
    left = ["Inventories", "Receivables", "Prepayments", "Investments", "Cash", "Goodwill", "Deposits", "Assets"]
    right = ["Equity", "Reserves", "Borrowings", "Payables", "Provisions", "Leases", "Zakat", "Liabilities"]
    words = []
    for k, (a, b) in enumerate(zip(left, right)):
        y = 100 + 30 * k
        words += [Word(a, 50, 200, y), Word(f"{k + 1},000,000", 320, 400, y), Word("2,000,000", 420, 500, y),
                  Word(b, 560, 700, y), Word(f"{k + 1}0,000,000", 820, 900, y), Word("4,000,000", 920, 1000, y)]
    rows = build_rows(words, 1100, 1)
    by_label = {r.label: r.values for r in rows}
    assert by_label["Inventories"] == [1_000_000, 2_000_000]
    assert by_label["Liabilities"] == [80_000_000, 4_000_000]


def _r(label, v, text=None):
    return Row(1, label, [v, None], text or label)


def test_pick_net_income_uses_attributable_section():
    rows = [_r("Profit for the period", 1382531), _r("Profit attributable to:", None),
            _r("Equity holders of the Parent", 1263101), _r("Non-controlling interests", 119430)]
    total, owners, nci, _ = pick_net_income(rows)
    assert (total.values[0], owners.values[0], nci.values[0]) == (1382531, 1263101, 119430)


def test_pick_net_income_without_minority():
    rows = [_r("Net (loss) profit after Zakat and tax", -964109)]
    total, owners, nci, _ = pick_net_income(rows)
    assert total.values[0] == -964109 and owners is None and nci is None


def test_pick_eps_on_next_line():
    rows = [_r("(Loss) earnings per share - Basic and", None), _r("diluted 5", -0.58)]
    assert pick_eps(rows).values[0] == -0.58


def test_norm_fixes_ocr_spelling():
    assert _norm("Proflt for the pariod") == "profit for the period"


def test_checks():
    ok = {"total_assets": 100, "total_equity": 40, "total_liabilities": 60, "total_liabilities_equity": 100,
          "net_income": 90, "nci": 10, "net_income_total": 100}
    assert checks({**ok, "eps": 0.9}) == {"balance": True, "net_income": True, "eps": True}
    bad = {**ok, "total_liabilities": 6, "net_income": 9, "eps": 240.0}
    assert checks(bad) == {"balance": False, "net_income": False, "eps": False}
    # إجمالي المطلوبات مقروء خطأ لكن مجموع مكوّناته يوازن
    fixed = {**ok, "total_liabilities": 6, "current_liabilities": 25, "noncurrent_liabilities": 35}
    assert checks(fixed)["balance"] is True


def test_detect_unit():
    head = "STATEMENT OF FINANCIAL POSITION\n(Expressed in Saudi Arabian Riyals unless otherwise stated)"
    assert detect_unit([Page(1, "ocr", head)]) == "SAR"
    assert detect_unit([Page(1, "ocr", "STATEMENT OF INCOME\nSAR'000")]) == "SAR000"


def test_statement_titles_with_ocr_glue():
    from bayan.extract.fields import _BS, _IS

    assert _IS.search("CONDENSED CONSOLIDATED STATEMENT OF PROFIT ORLOSS FOR THE THREE-MONTH")
    assert _IS.search("STATEMENT OF PROFT OR LOSS")
    assert _BS.search("STATEMENT OFFINANCIAL POSITION")


def test_pick_net_income_period_profit_label():
    rows = [_r("Gross profit", 200000), _r("Period profit", 87040811), _r("Other comprehensive income", 5000)]
    total, _, _, _ = pick_net_income(rows)
    assert total.values[0] == 87040811


def test_comprehensive_income_used_only_without_income_statement():
    from bayan.extract.fields import statement_rows

    ci = Page(5, "ocr", "CONDENSED INTERIM STATEMENT OF COMPREHENSIVE INCOME", [_r("Profit for the period", 10)])
    pl = Page(4, "ocr", "CONDENSED INTERIM STATEMENT OF PROFIT OR LOSS", [_r("Profit for the period", 7)])
    assert [r.values[0] for r in statement_rows([ci])["is"]] == [10]
    assert [r.values[0] for r in statement_rows([pl, ci])["is"]] == [7]


def test_numbers_above_label_are_joined():
    from bayan.extract.fields import _join_offset_lines

    rows = [Row(1, "", [26907856, 26512471], "26,907,856 26,512,471"), Row(1, "Total assets", [None, None]),
            Row(1, "Equity", [None, None])]
    out = _join_offset_lines(rows, [425.0, 433.2, 456.0], 595)
    assert [(r.label, r.values[0]) for r in out] == [("Total assets", 26907856), ("Equity", None)]
    # أسطر متباعدة تباعدًا عاديًا لا تُدمج
    assert len(_join_offset_lines(rows, [400.0, 423.0, 446.0], 595)) == 3


def test_norm_fixes_short_ocr_errors():
    assert _norm("Totd assets") == "total assets"


def test_total_equity_prefers_total_over_attributable():
    from bayan.extract.fields import _fields

    bs = [_r("Total assets", 212628093), _r("Total liabilities", 180270436),
          _r("Total equity attributable to equity holders of the Bank", 32334364), _r("Total equity", 32357657)]
    page = Page(5, "text", "STATEMENT OF FINANCIAL POSITION", bs)
    assert _fields([page])["total_equity"] == 32357657


def test_total_equity_skips_subtotal_before_instrument():
    from bayan.extract.fields import _fields

    bs = [_r("Total assets", 479481536), _r("Total equity before Mudaraba Instrument (1)", 89130161),
          _r("Total equity (1+2)", 257050724), _r("Total liabilities", 222430812)]
    assert _fields([Page(5, "text", "STATEMENT OF FINANCIAL POSITION", bs)])["total_equity"] == 257050724


def test_wrapped_label_joined_with_its_numbers():
    from bayan.extract.fields import _join_wrapped_labels

    rows = [Row(1, "Net income attributed to the shareholders", [None, None]),
            Row(1, "after zakat and income tax", [306779, 286253]), Row(1, "Earnings per share", [1.2, 1.1])]
    out = _join_wrapped_labels(rows)
    assert out[0].label == "Net income attributed to the shareholders after zakat and income tax"
    assert out[0].values[0] == 306779 and len(out) == 2
    total, _, _, _ = pick_net_income(out)
    assert total.values[0] == 306779


def test_total_profit_preferred_over_continuing_operations():
    rows = [_r("Profit / (loss) for the period from continuing operations", 12431247),
            _r("Loss from discontinued operations", -687247), _r("Total profit / (loss) for the period", 11744000)]
    total, _, _, _ = pick_net_income(rows)
    assert total.values[0] == 11744000


def test_net_income_skips_operating_and_gross_profit():
    rows = [_r("Gross profit for the period", 150426294), _r("Operating profit for the period", 5861238),
            _r("Profit for the period from discontinued operations", 273425), _r("Profit for the period", 5502274)]
    total, _, _, _ = pick_net_income(rows)
    assert total.values[0] == 5502274


def test_insurance_net_profit_without_after_zakat():
    from bayan.extract.fields import Row, pick_net_income
    rows = [Row(1, "Profit for the year attributable to the shareholders before zakat and income tax", [116783.0, 96493.0], "Profit for the year attributable to the shareholders before zakat and income tax"),
            Row(1, "Zakat", [-13133.0, -11479.0], "Zakat"),
            Row(1, "Net profit for the year attributable to the shareholders", [103050.0, 84581.0], "Net profit for the year attributable to the shareholders")]
    total, owners, nci, _ = pick_net_income(rows)
    assert total.values[0] == 103050.0
    assert owners is None or owners.values[0] != 116783.0


def test_ocr_near():
    from bayan.extract.fields import _ocr_near
    assert _ocr_near(1080606000, 108060600000) is False   # خانتان ناقصتان: لا
    assert _ocr_near(108060600, 1080606000)               # خانة ناقصة
    assert _ocr_near(4835834, 4885834)                    # خانة مقروءة خطأ
    assert not _ocr_near(4835834, 3251058)                # رقم مختلف تمامًا
    assert not _ocr_near(-5, 5)


def test_reconcile_fixes_only_ocr_like_errors():
    from bayan.extract.fields import reconcile_balance
    x = {"total_assets": 829853, "total_equity": 527225, "total_liabilities": 302628,
         "total_liabilities_equity": 829853.0 * 10 + 3}
    assert reconcile_balance(dict(x)) == ["total_liabilities_equity"]  # خانة زائدة في الإجمالي
    y = {"total_assets": 82985, "total_equity": 527225, "total_liabilities": 302628,
         "total_liabilities_equity": 829853}
    assert reconcile_balance(y) == ["total_assets"] and y["total_assets"] == 829853
    z = {"total_assets": 829853, "total_equity": 567225, "total_liabilities": 302628,
         "total_liabilities_equity": 829853}
    assert reconcile_balance(z) == ["total_equity"] and z["total_equity"] == 527225
    w = {"total_assets": 829853, "total_equity": 100000, "total_liabilities": 302628,
         "total_liabilities_equity": 829853}
    assert reconcile_balance(w) == []                      # الفرق لا يشبه خطأ قراءة


def test_bs_title_split_over_lines():
    from bayan.extract.fields import _BS
    assert _BS.search("INTERIM CONDENSED CONSOLIDATED STATEMENT OF : a\nFINANCIAL POSITION")


def test_restatement_confirmed_by_eps_is_not_suspect():
    import pandas as pd
    from bayan.extract.consistency import field_status
    p = pd.DataFrame([
        {"file": "new", "older_file": "old", "field": "net_income", "status": "differ",
         "prev_in_newer": -5794571.0, "current_in_older": 12450956.0, "diff_pct": -146.5},
        {"file": "new", "older_file": "old", "field": "eps", "status": "differ",
         "prev_in_newer": -0.05, "current_in_older": 0.11, "diff_pct": -145.0},
    ])
    df = pd.DataFrame([{"ticker": "1", "file": "old", "fiscal_year": 2024, "fiscal_quarter": 1,
                        "revenue": None, "net_income": 12450956.0, "eps": 0.11,
                        "total_assets": None, "total_equity": None}])
    fs = field_status(df, p).set_index("field").status
    assert fs["net_income"] == "restated"
    p.loc[1, "prev_in_newer"] = 0.11   # ربحية السهم لم تتغير: الرقم مشكوك فيه
    p.loc[1, "status"] = "match"
    assert field_status(df, p).set_index("field").status["net_income"] == "suspect"



def test_truncated_net_income_fails_check():
    from bayan.extract.fields import checks
    x = {"total_assets": 5e9, "total_equity": 3e9, "total_liabilities": 2e9, "total_liabilities_equity": 5e9,
         "net_income": 179.0, "nci": None, "net_income_total": 179.0, "revenue": 8e8, "eps": 0.5}
    assert checks(x)["net_income"] is False
    x["net_income"] = x["net_income_total"] = 100_179_000.0
    assert checks(x)["net_income"] is True


def test_insurance_net_income_skips_investment_lines_and_joins_split_label():
    from bayan.extract.fields import Row, pick_net_income
    rows = [Row(1, "Net income on financial assets at fair value", [4914.0, 17608.0]),
            Row(1, "Net income from reinsurance contracts held", [927.0, 2351.0]),
            Row(1, "NET INCOME ATTRIBUTED TO THE", [None, None]),
            Row(1, "SHAREHOLDERS AFTER ZAKAT", [None, None]),
            Row(1, "AND INCOME TAX", [371350.0, 239116.0])]
    total, *_ = pick_net_income(rows)
    assert total.values[0] == 371350.0


def test_eps_prefers_attributable_over_operating_or_continuing():
    from bayan.extract.fields import Row, pick_eps
    rows = [Row(1, "Basic and diluted earnings per share (SR)", [None], "Basic and diluted earnings per share (SR)"),
            Row(1, "From operating profit", [1.97, 3.76], "From operating profit 1.97 3.76"),
            Row(1, "From profit attributable to equity holders of parent", [1.00, 2.03],
                "From profit attributable to equity holders of parent 1.00 2.03")]
    assert pick_eps(rows).values[0] == 1.00
    rows = [Row(1, "Earnings per share from continuing operations", [6.91], "Earnings per share from continuing operations 6.91"),
            Row(1, "Earnings per share from discontinued operation", [0.60], "Earnings per share from discontinued operation 0.60"),
            Row(1, "Earnings per share attributable to shareholders of the Parent", [7.37],
                "Earnings per share attributable to shareholders of the Parent 7.37")]
    assert pick_eps(rows).values[0] == 7.37


def test_owners_row_after_split_attributable_heading():
    # «Net loss attributable to:» مدموج مع أول صف: لا نأخذ صف الدخل الشامل الذي يليه
    rows = [Row(1, "Net loss for the period", [-13639156.0, -9147670.0]),
            Row(1, "Net loss attributable to:", [None, None]),
            Row(1, "Equity holders of the parent", [-13582306.0, -9080618.0]),
            Row(1, "Non-controlling interests", [-56850.0, -67052.0]),
            Row(1, "Total comprehensive loss attributable to:", [None, None]),
            Row(1, "Equity holders of the parent", [-2837403.0, -16057714.0]),
            Row(1, "Non-controlling interests", [-56850.0, -67052.0])]
    _, owners, nci, _ = pick_net_income(rows)
    assert owners.values[0] == -13582306.0 and nci.values[0] == -56850.0


def test_letter_spaced_labels_are_read_as_words():
    assert _norm("T O T A L L I A B I L I T I E S A N D E Q U I T Y") == "total liabilities and equity"
    assert _norm("T O T A L A S S E T S") == "total assets"


def test_old_insurance_net_income_is_shareholders_share():
    rows = [Row(1, "Net income / (loss) for the period", [11395.0, -15647.0]),
            Row(1, "Surp'us attributed to insurance operations", [-952.0, None]),
            Row(1, "Net income / (loss) attributable to shareholders before zakat", [10443.0, -15647.0]),
            Row(1, "Net income / (loss) attributable to shareholders' operations", [8193.0, -18897.0])]
    total, owners, nci, _ = pick_net_income(rows)
    assert total.values[0] == 8193.0 and owners.values[0] == 8193.0 and nci is None


def test_eps_heading_is_not_net_income():
    # «Earnings per share to / net income for the period / Basic 0.38» ليس صافي الربح
    rows = [Row(1, "Period profit", [53264087.0, 88616152.0]),
            Row(1, "Total comprehensive income", [53264087.0, 88616152.0]),
            Row(1, "Earnings per share to", [None, None]),
            Row(1, "net income for the", [None, None]),
            Row(1, "period (Saudi Riyals): 13", [None, None]),
            Row(1, "Basic", [0.38, 0.63])]
    total, owners, _, _ = pick_net_income(rows)
    assert total.values[0] == 53264087.0 and owners is None
