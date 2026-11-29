from basic_rag.text_cleaning import clean_text


def test_joins_hyphenated_line_breaks():
    assert clean_text("learn-\ning is fun") == "learning is fun"


def test_single_newlines_become_spaces_but_paragraphs_stay():
    assert clean_text("line one\nline two\n\nnew paragraph") == "line one line two\n\nnew paragraph"


def test_collapses_spaces_and_removes_control_characters():
    assert clean_text("a   b\x00 \t c") == "a b c"


def test_normalises_ligatures():
    assert clean_text("e\ufb03cient") == "efficient"


def test_empty_input():
    assert clean_text("") == ""
    assert clean_text("   \n\n  ") == ""
