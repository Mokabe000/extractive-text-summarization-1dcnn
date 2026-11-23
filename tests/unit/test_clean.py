import pytest
from src.summarizer.preprocessing.cleaner import clean


def test_header_removed():
    assert clean("(CNN) -- Hello world.") == "Hello world."

def test_header_with_location_and_emdash():
    assert clean("LONDON, England (CNN) — Hello.") == "Hello."

def test_repeated_header():
    assert clean("(CNN) -- (CNN) -- Hello.") == "Hello."

def test_byline_removed():
    assert clean("By John Smith, CNN. The story begins.") == "The story begins."

def test_quotes():
    assert clean("Il dit « bonjour » et “hello”.") == 'Il dit "bonjour" et "hello".'

def test_apostrophe():
    assert clean("don’t") == "don't"

def test_multiple_spaces():
    assert clean("a   b\t\tc\n\nd") == "a b c d"

def test_dashes():
    assert clean("a – b — c") == "a - b - c"

def test_case_and_final_punctuation_kept():
    assert clean("Hello World. Next one!") == "Hello World. Next one!"

@pytest.mark.parametrize("x", [
    "(CNN) -- (CNN) -- A  « test ».",
    "  By Jane Doe, CNN. Hello   “x”  ",
    "plain text",
    "",
])
def test_idempotent(x):
    assert clean(clean(x)) == clean(x)