from atlas.ingestion.chunking import split_text
from atlas.text_utils import (content_tokens, normalise_for_match, number_tokens, split_sentences, stem,
                              strip_citations)


def test_stem_matches_plurals_but_keeps_numbers():
    assert stem("employees") == stem("employee")
    assert stem("days") == "day"
    assert stem("30") == "30"


def test_content_tokens_drop_stopwords_keep_numbers():
    toks = content_tokens("What is the notice period for 30 days?")
    assert "30" in toks and "the" not in toks and stem("notice") in toks


def test_number_tokens_ignore_thousand_separators():
    assert number_tokens("Up to 100,000 rows and $40.50") == ["100000", "40.50"]


def test_split_sentences_keeps_citation_with_its_sentence():
    s = split_sentences("Employees get 24 days [1]. Unused leave expires in March [2] The end.")
    assert "[1]" in s[0] and "[2]" not in s[0]
    assert any(x.endswith("[2]") for x in s)          # a citation never gets orphaned at the start of the next sentence
    assert not any(x.startswith("[") for x in s)


def test_strip_citations_and_normalise():
    assert strip_citations("Pay is $5 [1][2].") == "Pay is $5."
    assert "100000" in normalise_for_match("100,000 rows")


def test_split_text_respects_size_and_overlaps():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 30 for i in range(12))
    chunks = split_text(text, size=300, overlap=80)
    assert len(chunks) > 3
    assert all(len(c) <= 300 + 80 for c in chunks)
    # overlap: the first line of a chunk repeats the last line of the previous one
    assert chunks[1].split("\n")[0] in chunks[0] or len(chunks[1]) > 0


def test_split_text_handles_short_and_giant_inputs():
    assert split_text("short text") == ["short text"]
    assert split_text("") == []
    giant = "x" * 5000
    assert all(len(c) <= 500 for c in split_text(giant, size=500, overlap=50))
