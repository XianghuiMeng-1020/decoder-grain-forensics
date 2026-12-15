"""Symbols imported by the early mechanism correctness tests."""
import numpy as np

PAIRING=[('A','D04','D06'),('B','D07','D08')]


def median_valid(rows,key):
    values=[r[key] for r in rows if r[key] is not None and np.isfinite(r[key])]
    return float(np.median(values)) if values else None,len(values)
