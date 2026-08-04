def test_scorecards_come_from_default_domain_pack():
    from resume_rag.recruiter import SCORECARDS

    ids = {c["id"] for c in SCORECARDS}
    assert "head_of_ops_general" in ids
    assert "uav_pilot" not in ids  # only in the aerospace_defence example pack


def test_get_scorecard_still_works():
    from resume_rag.recruiter import get_scorecard

    card = get_scorecard("b2b_sales")
    assert card is not None
    assert card["title"]
