"""Class-level item analysis (classical test theory)."""
from __future__ import annotations

import numpy as np


def item_analysis(responses: list[list[str]], key: str, options: str, group_frac=0.27):
    """Per question: facility p (share correct), discrimination D (upper 27%
    minus lower 27% by total score), point-biserial r, option counts, review hints.

    A negative D means the strongest students got it *wrong* more often than
    the weakest: the classic sign of a wrong answer key or a misleading item.
    """
    R = np.array(responses)
    n, nq = R.shape
    correct = (R == np.array(list(key))[None, :]).astype(float)
    total = correct.sum(axis=1)
    order = np.argsort(total)
    g = max(1, int(round(group_frac * n)))
    low, high = order[:g], order[-g:]
    rows = []
    for q in range(nq):
        p = correct[:, q].mean()
        D = correct[high, q].mean() - correct[low, q].mean()
        rest = total - correct[:, q]  # corrected item-total correlation
        rpb = float(np.corrcoef(correct[:, q], rest)[0, 1]) if correct[:, q].std() > 0 and rest.std() > 0 else float("nan")
        counts = {o: int((R[:, q] == o).sum()) for o in options}
        counts["blank"] = int((R[:, q] == "").sum())
        counts["review"] = int(np.isin(R[:, q], ["*", "?"]).sum())
        hints = []
        if D < 0:
            hints.append("NEGATIVE discrimination: check the answer key")
        elif D < 0.2:
            hints.append("weak discrimination")
        if p < 0.3:
            hints.append("hard")
        elif p > 0.9:
            hints.append("very easy")
        top_wrong = max((o for o in options if o != key[q]), key=lambda o: counts[o])
        if counts[top_wrong] > counts[key[q]]:
            hints.append(f"more students chose {top_wrong} than the key {key[q]}")
        rows.append(dict(question=q + 1, key=key[q], facility=round(p, 3), discrimination=round(D, 3),
                         point_biserial=round(rpb, 3), **counts, notes="; ".join(hints)))
    return rows


def kr20(responses, key):
    """Kuder-Richardson 20: internal-consistency reliability of the whole test."""
    R = np.array(responses)
    c = (R == np.array(list(key))[None, :]).astype(float)
    k = c.shape[1]
    p = c.mean(axis=0)
    var = c.sum(axis=1).var(ddof=1) if len(c) > 1 else 0
    return float(k / (k - 1) * (1 - (p * (1 - p)).sum() / var)) if var > 0 and k > 1 else float("nan")
