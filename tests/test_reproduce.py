from src.reproduce import compute, differences


def test_reported_numbers_match_the_paper():
    assert differences(compute()) == []
