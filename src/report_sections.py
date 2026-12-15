"""Lets several scripts write their own section of one report; the analysis text below the marker is never touched."""
import os
import re

from src.reporting import ANALYSIS_MARK


def update_section(path, key, body, title):
    begin, end = f"<!-- BEGIN {key} -->", f"<!-- END {key} -->"
    block = f"{begin}\n{body.rstrip()}\n{end}"
    if os.path.exists(path):
        text = open(path, encoding="utf-8").read()
    else:
        text = f"{title}\n\n{ANALYSIS_MARK}\n\n(write your own analysis here)\n"
    if begin in text:
        text = re.sub(re.escape(begin) + r".*?" + re.escape(end), lambda _: block, text, count=1, flags=re.S)
    else:
        text = text.replace(ANALYSIS_MARK, block + "\n\n" + ANALYSIS_MARK, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
