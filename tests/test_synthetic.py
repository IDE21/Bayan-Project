from bayan.extract.fields import extract
from bayan.synthetic import make_panel, write_report


def test_synthetic_report_is_extracted_exactly(tmp_path):
    truth = make_panel(n_companies=1)
    cur, prev = truth.iloc[8].to_dict(), truth.iloc[4].to_dict()
    path = tmp_path / "S001_2022Q1_En.pdf"
    write_report(path, cur, prev)
    x = extract(path)
    for k in ("revenue", "net_income", "total_assets", "total_equity", "total_liabilities"):
        assert x[k] == cur[k], k
    assert x["net_income_prev"] == prev["net_income"]
    assert x["checks"]["balance"] and x["checks"]["net_income"]
