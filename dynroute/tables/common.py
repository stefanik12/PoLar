"""Printing a recomputed table next to the paper's numbers."""


def fmt(v):
    """A cell as the paper prints it: '–' for None, integers (counts) as they are, other numbers to 3 decimals
    without the leading zero."""
    if v is None:
        return "–"
    if isinstance(v, int):
        return str(v)
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0.") else "-" + s[2:] if s.startswith("-0.") else s   # .123 / -.123 / 20.800


def show(title, cols, rows, paper, tol=.0005):
    """rows: [(label, {col: value})]; paper: {label: [value per col]} (None = not in the paper).
    A cell that differs from the paper by more than `tol` (a number, or {row label: number}) is printed as
    'new (paper old)'."""
    print(f"\n{title}")
    # label column: longest label + 2; value columns: at least 16 characters, wider for long headers
    width, w = max(len(r[0]) for r in rows) + 2, [max(16, len(c) + 2) for c in cols]
    print(" " * width + "".join(f"{c:>{n}}" for c, n in zip(cols, w)))
    n_diff = 0
    for label, vals in rows:
        cells = []
        for c, p in zip(cols, paper.get(label, [None] * len(cols))):   # a row the paper lacks: nothing to compare
            v = vals.get(c)                                             # missing column -> None -> '–'
            cell = fmt(v)
            t = tol.get(label, .0005) if isinstance(tol, dict) else tol   # per-row tolerance, default .0005
            if p is not None and v is not None and abs(v - p) > t:      # compared only where both values exist
                cell, n_diff = f"{cell} ({fmt(p)})", n_diff + 1
            cells.append(cell)
        print(f"{label:<{width}}" + "".join(f"{c:>{n}}" for c, n in zip(cells, w)))
    print(f"-> {n_diff} cell(s) differ from the paper (paper value in brackets)")
