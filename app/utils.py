import re

def normalize_colname(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", c.strip().lower())

def pick_col(cols, patterns):
    for pat in patterns:
        r = re.compile(pat)
        for c in cols:
            if r.search(c):
                return c
    return None
