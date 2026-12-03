import pytest

from refcheck_mcp.matching import (
    CitedRef,
    compare_authors,
    decide,
    family_key,
    normalize_text,
    same_work,
    title_similarity,
    title_word_diff,
)
from refcheck_mcp.models import Author, Paper


def paper(title, families, year, doi=None, source="crossref", **extra):
    authors = tuple(Author(name=f, family=f) for f in families)  # family name only
    return Paper(title=title, authors=authors, year=year, doi=doi, source=source, extra=extra)


DL = paper("Deep learning", ["LeCun", "Bengio", "Hinton"], 2015, doi="10.1038/nature14539")
BERT_ARXIV = paper(
    "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
    ["Devlin", "Chang", "Lee", "Toutanova"],
    2018,
    doi="10.48550/arxiv.1810.04805",
    source="arxiv",
)
BERT_ACL = paper(
    "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
    ["Devlin", "Chang", "Lee", "Toutanova"],
    2019,
    doi="10.18653/v1/n19-1423",
)


# ---------- normalising ----------


def test_normalize_text_strips_case_accents_html_punctuation():
    assert normalize_text("  <i>Héllo</i>,   World!  ") == "hello world"


def test_title_similarity_ignores_formatting():
    assert title_similarity("Deep Learning.", "deep  learning") == 100.0
    assert title_similarity("Deep learning", "Shallow parsing") < 60


@pytest.mark.parametrize(
    "name",
    [
        "J. Smith",
        "John Smith",
        "Smith, J.",
        "Smith J",
        "Smith JA",
        "John Smith Jr.",
        "J. A. Smith",
        "Smith et al.",
        "J. Smith, et al",
        "Smith and others",
    ],
)
def test_family_key_formats(name):
    assert family_key(name) == "smith"


def test_family_key_particles_and_accents():
    assert family_key("Jan van der Berg") == family_key("van der Berg") == "berg"
    assert family_key("José García") == "garcia"
    assert family_key("Andrew Ng") == "ng"  # short family names are not mistaken for initials


def test_compare_authors_skips_et_al_and_allows_small_typos():
    found = (Author("Jürgen Schmidhuber", "Schmidhuber"), Author("Sepp Hochreiter", "Hochreiter"))
    matched, missing = compare_authors(
        ("S. Hochreiter", "J. Schmidthuber", "et al.", "A. Nobody"), found
    )
    assert matched == ("S. Hochreiter", "J. Schmidthuber")
    assert missing == ("A. Nobody",)


def test_same_work_preprint_and_published():
    assert same_work(BERT_ARXIV, BERT_ACL)
    assert not same_work(DL, BERT_ACL)


# ---------- verdicts ----------


def test_verified_exact():
    ref = CitedRef("Deep Learning", ("Y. LeCun", "Y. Bengio", "G. Hinton"), 2015)
    a = decide(ref, [DL])
    assert a.verdict == "verified"
    assert a.matched.paper is DL
    assert a.mismatches == []


def test_year_off_by_one_is_only_a_note():
    a = decide(CitedRef("Deep learning", ("LeCun",), 2016), [DL])
    assert a.verdict == "verified"
    assert "off by one" in a.notes[0]


def test_wrong_year():
    a = decide(CitedRef("Deep learning", ("LeCun",), 2019), [DL])
    assert a.verdict == "details_wrong"
    assert [m.message for m in a.mismatches] == ["year: cited 2019, actual 2015"]


def test_wrong_author():
    a = decide(CitedRef("Deep learning", ("LeCun", "Goodfellow"), 2015), [DL])
    assert a.verdict == "details_wrong"
    assert a.mismatches[0].field == "authors"
    assert a.mismatches[0].cited == ["Goodfellow"]


def test_slightly_altered_title():
    ref = CitedRef(
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Generation",
        ("Devlin",),
        2019,
    )
    a = decide(ref, [BERT_ACL])
    assert a.verdict == "details_wrong"
    assert [m.field for m in a.mismatches] == ["title"]


def test_invented_paper_is_not_found():
    ref = CitedRef("Quantum gradient folding for sparse llama herding", ("Z. Fake",), 2021)
    a = decide(ref, [DL, BERT_ACL])
    assert a.verdict == "not_found"
    assert a.matched is None


def test_no_candidates_is_not_found():
    assert decide(CitedRef("Anything", (), 2020), []).verdict == "not_found"


def test_preprint_and_published_are_not_ambiguous_and_year_picks_version():
    ref = CitedRef(BERT_ACL.title, ("Devlin", "Toutanova"), 2018)
    a = decide(ref, [BERT_ACL, BERT_ARXIV])
    assert a.verdict == "verified"
    assert a.matched.paper is BERT_ARXIV  # 2018 matches the preprint exactly


def test_two_different_works_with_same_title_are_ambiguous():
    other = paper("Deep learning", ["Goodfellow", "Bengio", "Courville"], 2016, doi="10.1/book")
    a = decide(CitedRef("Deep learning"), [DL, other])
    assert a.verdict == "ambiguous"


def test_authors_disambiguate_same_title():
    other = paper("Deep learning", ["Goodfellow", "Bengio", "Courville"], 2016, doi="10.1/book")
    a = decide(CitedRef("Deep learning", ("Goodfellow", "Courville"), 2016), [DL, other])
    assert a.verdict == "verified"
    assert a.matched.paper is other


# ---------- DOI cases ----------


def test_correct_doi_pins_the_paper():
    ref = CitedRef("Deep learning", ("LeCun",), 2015, doi="10.1038/nature14539")
    a = decide(ref, [], doi_record=DL, doi_checked=True)
    assert a.verdict == "verified"


def test_fake_doi_but_real_paper():
    ref = CitedRef("Deep learning", ("LeCun",), 2015, doi="10.1038/fake123")
    a = decide(ref, [DL], doi_record=None, doi_checked=True)
    assert a.verdict == "details_wrong"
    assert a.mismatches[0].field == "doi"
    assert "does not exist" in a.mismatches[0].message
    assert "10.1038/nature14539" in a.mismatches[0].message


def test_doi_of_a_different_paper():
    ref = CitedRef("Deep learning", ("LeCun",), 2015, doi=BERT_ACL.doi)
    a = decide(ref, [DL], doi_record=BERT_ACL, doi_checked=True)
    assert a.verdict == "details_wrong"
    assert "belongs to a different paper" in a.mismatches[0].message


def test_fake_doi_and_invented_paper():
    ref = CitedRef("Totally invented work on nothing", ("Nobody",), 2020, doi="10.9999/nope")
    a = decide(ref, [DL], doi_record=None, doi_checked=True)
    assert a.verdict == "not_found"
    assert "does not exist" in a.notes[0]


def test_to_dict_is_json_friendly():
    import json

    a = decide(CitedRef("Deep learning", ("LeCun",), 2019), [DL])
    data = a.to_dict()
    json.dumps(data)
    assert data["verdict"] == "details_wrong"
    assert data["matched"]["title_score"] == 100.0


# ---------- found by the eval (fix loop) ----------


def test_same_family_name_but_different_first_name_is_flagged():
    # broken-011: "Yuheng Li" is not "Chunyuan Li", even though both are "Li".
    found = (
        Author("Haotian Liu", "Liu"),
        Author("Chunyuan Li", "Li"),
        Author("Yong Jae Lee", "Lee"),
    )
    matched, missing = compare_authors(("Haotian Liu", "Yuheng Li", "Yong Jae Lee"), found)
    assert missing == ("Yuheng Li",)


@pytest.mark.parametrize(
    "cited, real",
    [
        ("J. Smith", Author("John Smith", "Smith")),
        ("Smith, J.", Author("John Smith", "Smith")),
        ("Smith J", Author("John Smith", "Smith")),
        ("Smith", Author("John Smith", "Smith")),  # no first name cited
        ("J. Smith", Author("Smith", "Smith")),  # no first name in the record
        ("Jörn-Henrik Jacobsen", Author("Jorn-Henrik Jacobsen")),  # arXiv: no family field
        ("van der Berg", Author("Jan van der Berg", "van der Berg")),
        ("J. D. Watson", Author("J. D. WATSON", "WATSON")),  # upper case on Crossref
    ],
)
def test_first_name_check_keeps_normal_variants(cited, real):
    assert compare_authors((cited,), (real,)) == ((cited,), ())


def test_added_word_in_long_title_is_flagged():
    # broken-013: overall similarity is 95 ("same"), but a word was added.
    cited = "Chain-of-thought prompting elicits reasoning in large vision-language models"
    real = "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"
    assert title_similarity(cited, real) >= 95
    assert title_word_diff(cited, real) == (["vision"], [])
    a = decide(CitedRef(cited, ("Jason Wei",), 2022), [paper(real, ["Wei"], 2022)])
    assert a.verdict == "details_wrong"
    assert "not in the real title: vision" in a.mismatches[0].message


@pytest.mark.parametrize(
    "cited, real",
    [
        ("Theory of planned behaviour", "The theory of planned behavior"),  # spelling, filler
        ("Language-image pretraining", "Language-Image Pre-training"),  # joined vs split
        ("Language image pre training", "Language-Image Pretraining"),
        ("Vision & language", "Vision and Language"),
        ("What's up with VLMs?", 'What\'s "up" with VLMs'),
    ],
)
def test_harmless_title_differences_are_not_flagged(cited, real):
    assert title_word_diff(cited, real) == ([], [])


def test_changed_number_in_title_is_flagged():
    added, dropped = title_word_diff(
        "Kinetics-600 human action dataset", "Kinetics-700 human action dataset"
    )
    assert (added, dropped) == (["600"], ["700"])
