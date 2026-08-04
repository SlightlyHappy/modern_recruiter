def test_chunk_text_short_text_returns_single_chunk():
    from resume_rag.extract import chunk_text

    chunks = chunk_text("Jordan Micallef, Head of Operations.")
    assert len(chunks) == 1


def test_chunk_text_long_text_splits_with_overlap():
    from resume_rag.extract import chunk_text

    long_text = ("Sentence number %d about operations leadership. " % i for i in range(400))
    text = "".join(long_text)
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert len(chunks) > 1
    # consecutive chunks share content at the boundary (the overlap)
    assert chunks[0][-20:] in text
    assert chunks[1][:20] in text


def test_chunk_text_empty_string_returns_no_chunks():
    from resume_rag.extract import chunk_text

    assert chunk_text("") == []


def test_chunk_text_prefers_paragraph_boundary():
    from resume_rag.extract import chunk_text

    text = "A" * 400 + "\n\n" + "B" * 400
    chunks = chunk_text(text, chunk_size=420, overlap=20)
    assert chunks[0].strip().endswith("A")
