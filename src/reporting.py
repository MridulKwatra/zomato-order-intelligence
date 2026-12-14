import os
import numpy as np

ANALYSIS_MARK = "<!-- ANALYSIS: written by me, kept when the script is re-run -->"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False, name=None):
        cells = [f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def write_report(path, generated):
    """Write generated tables/text, but keep anything written below ANALYSIS_MARK."""
    tail = "\n\n(write your own analysis here)\n"
    if os.path.exists(path):
        old = open(path, encoding="utf-8").read()
        if ANALYSIS_MARK in old:
            tail = old.split(ANALYSIS_MARK, 1)[1]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(generated.rstrip() + "\n\n" + ANALYSIS_MARK + tail)