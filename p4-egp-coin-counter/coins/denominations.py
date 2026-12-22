"""Egyptian coin specifications used for classification.

Current circulating coins (sources: Numista catalogue entries N#13799, N#26558
and the 50-piastre small-type listing):
  25 piastres  nickel-plated steel (silver colour)           21 mm
  50 piastres  brass-plated steel (gold colour), 2007-date   23 mm
  1 pound      bimetallic: brass centre in nickel ring       25 mm
The older large 50-piastre coin (2005, all brass) is also 25 mm: it has the
same size as the 1-pound coin and only colour tells them apart.

Edit or extend this list (or pass --spec my_coins.json) for other coins.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Coin:
    key: str
    label: str
    value_egp: float
    diameter_mm: float
    colour: str          # silver | gold | bimetal (gold centre, silver ring)
    legacy: bool = False


CURRENT = [
    Coin("25pt", "25 PT", 0.25, 21.0, "silver"),
    Coin("50pt", "50 PT", 0.50, 23.0, "gold"),
    Coin("1egp", "1 EGP", 1.00, 25.0, "bimetal"),
]
LEGACY = [
    Coin("50pt_old", "50 PT (2005, large)", 0.50, 25.0, "gold", legacy=True),
]

# ISO/IEC 7810 ID-1: bank cards, national ID cards, student cards
ID1_MM = (85.60, 53.98)


def load_spec(path=None, legacy=True):
    if path is None:
        return CURRENT + (LEGACY if legacy else [])
    import json
    from pathlib import Path
    return [Coin(**c) for c in json.loads(Path(path).read_text())]
