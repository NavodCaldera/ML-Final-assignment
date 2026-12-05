"""Tests for the deal verdict (src/app_logic/verdict.py); bands from the plan's Global Constraints."""

import pytest

from src.app_logic.verdict import Verdict, verdict

Q10, Q50, Q90 = 4e6, 5e6, 6e6


@pytest.mark.parametrize(
    ("asking", "label"),
    [
        (3.0e6, "Suspiciously cheap"),  # below 0.8 x q10 = 3.2M
        (3.2e6, "Good deal"),  # exactly 0.8 x q10
        (4e6, "Fair"),  # q10 is inside the range
        (6e6, "Fair"),  # q90 is inside the range
        (6.1e6, "Overpriced"),
    ],
)
def test_verdict_bands(asking, label):
    result = verdict(asking, Q10, Q50, Q90)
    assert isinstance(result, Verdict)
    assert result.label == label
    assert result.detail  # every verdict explains itself


def test_verdict_fair_says_side_of_median():
    assert "below" in verdict(4.5e6, Q10, Q50, Q90).detail
    assert "above" in verdict(5.5e6, Q10, Q50, Q90).detail


def test_verdict_rejects_implausible_asking():
    """75 typed instead of 7,500,000 must be refused, never called 'Suspiciously cheap'."""
    with pytest.raises(ValueError, match="500,000"):
        verdict(75, Q10, Q50, Q90)


def test_verdict_rejects_crossed_quantiles():
    with pytest.raises(ValueError):
        verdict(5e6, 6e6, 5e6, 4e6)
