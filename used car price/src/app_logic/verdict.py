"""Deal verdict: compare an asking price with the model's fair range (PLAN section 10, plan Global Constraints).

Bands (cheap_factor = 0.8 by default):
    asking < 0.8 x q10          -> Suspiciously cheap
    0.8 x q10 <= asking < q10   -> Good deal
    q10 <= asking <= q90        -> Fair (below or above the median)
    asking > q90                -> Overpriced
An asking price below PRICE_MIN is refused (most likely typed in lakhs or with a missing digit), so a typo is never
reported as "Suspiciously cheap".
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import PRICE_MIN


@dataclass(frozen=True)
class Verdict:
    label: str
    detail: str


def _rs(value: float) -> str:
    return f"Rs. {value:,.0f}"


def verdict(asking: float, q10: float, q50: float, q90: float, cheap_factor: float = 0.8) -> Verdict:
    if not asking >= PRICE_MIN:  # also catches NaN
        raise ValueError(
            f"An asking price of {_rs(asking)} is below Rs. {PRICE_MIN:,}. Enter the full price in rupees "
            "(for example 7,500,000, not 75 lakhs)."
        )
    if q10 > q90:
        raise ValueError(f"The price range is crossed (q10 {_rs(q10)} > q90 {_rs(q90)}).")

    if asking < cheap_factor * q10:
        gap = 1 - asking / q10
        return Verdict(
            "Suspiciously cheap",
            f"The asking price is {gap:.0%} below the low end of the fair range. Prices this low often hide a "
            "problem: check the accident history, the documents and any unpaid lease balance before paying.",
        )
    if asking < q10:
        return Verdict(
            "Good deal",
            f"The asking price is {_rs(q10 - asking)} below the low end of the fair range. Still inspect the car "
            "and its documents.",
        )
    if asking <= q90:
        if asking == q50:
            where = "right at the typical (median) price"
        else:
            side = "below" if asking < q50 else "above"
            where = f"{_rs(abs(asking - q50))} {side} the typical (median) price for a car like this"
        return Verdict("Fair", f"The asking price is inside the fair range, {where}.")
    return Verdict(
        "Overpriced",
        f"The asking price is {_rs(asking - q90)} ({asking / q90 - 1:.0%}) above the high end of the fair range. "
        "There is room to negotiate, unless the car has something the model does not see (e.g. a rare trim).",
    )
