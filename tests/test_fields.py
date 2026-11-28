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
