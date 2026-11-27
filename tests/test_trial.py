from bayan.extract.trial import candidates, numbers


def test_arabic_indic_and_thousands():
    assert 35565517.0 in numbers("إيرادات ٣٥,٥٦٥,٥١٧")
    assert 4967115760.0 in numbers("٤,٩٦٧,١١٥,٧٦٠")


def test_negative_in_parentheses_kept_as_absolute():
    assert 964109.0 in numbers("(964,109)")


def test_arabic_decimal_comma_is_a_candidate():
    assert 1.36 in candidates("1,36")
    assert 0.316 in candidates("0,316") or 0.316 in numbers("٠,٣١٦")


def test_plain_decimal():
    assert 0.75 in numbers("EPS 0.75")


def test_ocr_zero_read_as_comma():
    from bayan.extract.trial import zero_as_separator

    assert zero_as_separator("2066606710".translate(str.maketrans("", ""))[:9]) == "2,666,671"
    assert 2666671.0 in numbers("٢٠٦٦٦٠٦٧١", ocr_commas=True)
    assert 2666671.0 not in numbers("٢٠٦٦٦٠٦٧١")
    assert zero_as_separator("1234567") is None
