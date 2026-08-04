def test_tag_text_uses_default_pack_skill_patterns():
    from resume_rag.taxonomy import tag_text

    tags = tag_text("Led operations and P&L for a manufacturing plant, managed a team of 40.")
    assert "ops_leadership" in tags
    assert "leadership" in tags


def test_role_boost_tags_matches_default_role_aliases():
    from resume_rag.taxonomy import role_boost_tags

    tags = role_boost_tags("Operations")
    assert "operations" in tags


def test_no_uav_terms_in_default_pack_tagging():
    from resume_rag.taxonomy import tag_text

    tags = tag_text("Experienced UAV test pilot with 500 flight hours on fixed wing drones.")
    assert "uav_pilot" not in tags  # that skill tag only exists in the example domain pack
