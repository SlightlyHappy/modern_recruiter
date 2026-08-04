def test_person_id_is_stable_for_same_email():
    from resume_rag.identity import person_id

    a = person_id("jordan.micallef@example.com", "", "Jordan Micallef", "Operations")
    b = person_id("jordan.micallef@example.com", "", "Jordan Micallef", "Operations")
    assert a == b


def test_person_id_differs_for_different_people():
    from resume_rag.identity import person_id

    a = person_id("jordan.micallef@example.com", "", "Jordan Micallef", "Operations")
    b = person_id("casey.odonnell@example.com", "", "Casey O'Donnell", "Operations")
    assert a != b


def test_normalize_email_lowercases_and_strips():
    from resume_rag.identity import normalize_email

    assert normalize_email("  Jordan.Micallef@EXAMPLE.com  ") == "jordan.micallef@example.com"


def test_resolve_name_prefers_csv_name_over_text_guess():
    from resume_rag.identity import resolve_name

    name = resolve_name(
        text_guess="J Micallef",
        filename="resume.pdf",
        csv_name="Jordan Micallef",
        email="jordan.micallef@example.com",
    )
    assert name == "Jordan Micallef"
