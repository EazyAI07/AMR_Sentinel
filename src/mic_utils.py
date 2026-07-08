"""MIC parsing utilities for ATLAS AMR data.
MIC values are doubling-dilution series with interval censoring:
  '<=0.06' (left-censored), '0.5' (exact), '>16' (right-censored).
We map each to a log2-MIC value. Censored values are placed at one
dilution beyond the reported boundary (standard convention), which is
conservative and preserves the ordinal doubling structure.
"""
import numpy as np
import re

def parse_mic_to_log2(val):
    """Return log2(MIC in mg/L). NaN if unparseable/blank."""
    if val is None:
        return np.nan
    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "none"):
        return np.nan
    censor = None
    if s.startswith("<="):
        censor = "left"; s = s[2:]
    elif s.startswith(">="):
        censor = "right"; s = s[2:]
    elif s.startswith("<"):
        censor = "left"; s = s[1:]
    elif s.startswith(">"):
        censor = "right"; s = s[1:]
    try:
        x = float(s)
    except ValueError:
        m = re.search(r"[-+]?\d*\.?\d+", s)
        if not m:
            return np.nan
        x = float(m.group())
    if x <= 0:
        return np.nan
    l2 = np.log2(x)
    # shift censored obs one dilution beyond boundary
    if censor == "left":
        l2 = l2 - 1.0
    elif censor == "right":
        l2 = l2 + 1.0
    return l2

def censor_flag(val):
    s = str(val).strip()
    if s.startswith("<"): return -1
    if s.startswith(">"): return 1
    return 0
