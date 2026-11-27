"""Independent arithmetic audit of the static lesson, not a simulator.

Use decimal repeated multiplication instead of the note's power formula, and
exact rational minors instead of a numerical rank tolerance. No sampled data.
"""

from ast import literal_eval
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction as F
from itertools import combinations
from math import isclose, log, sqrt
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
NOTE = (ROOT / "docs/mathematical-foundations.md").read_text()
PAGE = (ROOT / "frontend/src/pages/learn.astro").read_text()
NOTE_ROWS = {cells[0]: cells[1:] for line in NOTE.splitlines()
             if (cells := [c.strip() for c in line.strip("|").split("|")])
             and cells[0] in {"0", "1", "4", "12"}}
PAGE_ROWS = {row[0]: row[1:] for row in literal_eval(
    re.search(r"const paths = (\[.*?\]);", PAGE, re.S).group(1)
)}


def rank_two_columns(rows):
    if any(a * d - b * c != 0 for (a, b), (c, d) in combinations(rows, 2)):
        return 2
    return int(any(a or b for a, b in rows))


@pytest.mark.parametrize("rho", [Decimal("0.95"), Decimal("0.50")])
def test_mean_paths_and_displayed_numbers(rho):
    # Independent scalar recurrence: retain a fraction of the excess each week.
    excess = Decimal(30)
    column = 0 if rho == Decimal("0.95") else 1
    for week in range(13):
        if week in (0, 1, 4, 12):
            spread = 100 + excess
            loss = 50_000 * excess
            spread_text = f"{spread.quantize(Decimal('0.000001'), rounding=ROUND_HALF_UP):.6f}"
            pnl_text = "−" + f"{loss.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,.2f}"
            for rows in (NOTE_ROWS, PAGE_ROWS):
                assert rows[str(week)][column] == spread_text
                assert rows[str(week)][column + 2] == pnl_text
            assert excess == 30 * rho**week
        excess *= rho


def test_stationarity_noise_and_half_lives():
    for rho, variance, sd_text in [(F(95, 100), F(975, 10000), "0.312250"),
                                   (F(1, 2), F(3, 4), "0.866025")]:
        assert rho**2 + variance == 1
        assert f"{sqrt(float(variance)):.6f}" == sd_text
        assert sd_text in NOTE and sd_text in PAGE
        half_life = log(0.5) / log(float(rho))
        assert isclose(float(rho)**half_life, 0.5)
        if rho == F(95, 100):
            assert f"{half_life:.6f}" == "13.513407"
            assert rho**13 > F(1, 2) >= rho**14
            assert "13.513407" in NOTE and "13.513407" in PAGE
        else:
            assert half_life == 1
    assert F(3)**2 == 9
    assert F(1, 4)**2 == F(625, 10000)


def test_matrices_and_observability():
    h = [(F(30), F(30)), (F(1), F(1, 5)), (F(1, 5), F(1))]
    ha = [(a * F(95, 100), b * F(1, 2)) for a, b in h]
    assert ha == [(F("28.5"), F(15)), (F("0.95"), F("0.1")),
                  (F("0.19"), F("0.5"))]
    assert h[1][0] * h[2][1] - h[1][1] * h[2][0] == F("0.96")
    assert rank_two_columns(h) == rank_two_columns(h + ha) == 2
    assert rank_two_columns(h[:1]) == 1
    assert h[0][0] * ha[0][1] - h[0][1] * ha[0][0] == -405
    assert rank_two_columns([h[0], ha[0]]) == 2
    assert rank_two_columns([h[0], (F(15), F(15))]) == 1
    # Recover a general mixed state from two exact spreads, not just unit shocks.
    f, liquidity = F(7, 3), F(-2, 5)
    z0 = f + liquidity
    z1 = F("0.95") * f + F("0.50") * liquidity
    recovered_f = (z1 - F("0.50") * z0) / F("0.45")
    assert recovered_f == f
    assert z0 - recovered_f == liquidity


def test_portfolio_levels_and_increments():
    cs01 = 50_000
    initial = -cs01 * (130 - 100)
    assert initial == -1_500_000
    assert -cs01 * (F("128.5") - 100) - initial == 75_000
    assert -cs01 * (115 - 100) - initial == 750_000
