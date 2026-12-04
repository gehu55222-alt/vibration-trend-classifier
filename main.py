#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun).

Reads a JSON line {timestamps, values} from each .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {label, onset_time} to the
matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Python 3.13 standard library only. Deterministic: no clock, no randomness,
no network. Two runs write identical bytes.

Method (levels in log10, which fits amplitudes spanning orders of
magnitude):
  1. Active vs inactive: readings far below the operating level (a low
     floor logged during inactive periods) are inactive. A lone low
     reading is a sensor glitch and still counts as active; a run of
     >= 2 low readings is an inactive period.
  2. Rules A / B: < 15 active readings, or an active span < 14 days,
     is insufficient_data, regardless of shape.
  3. A running median (window 3) over the active log-values removes
     isolated glitches for level analysis.
  4. Spike first: a peak that stands well above the levels just before
     and just after it, with the after-level back near the before-level,
     is a spike_recovery; its onset is where the rise to the peak begins.
  5. Otherwise a sustained end elevation is a rise or a step: the onset
     is where the level first crosses base + 20% of the total rise, and
     a still-climbing tail means sustained_rise, a flat tail step_stable.
  6. Rule C: a departure seen only in the last 2-5 elevated active
     readings, with under 7 days from the departure midpoint to the
     end, is insufficient_data (too little to confirm).
  7. Onset = midpoint between the last pre-departure active reading
     and the first elevated one (the true onset may fall in a gap).
"""
import json
import math
import os

# A reading is "low" (floor / inactive) when it is this far below the
# operating level (75th percentile of the values).
FLOOR_FRAC = 0.2
# A sustained end elevation is significant when the log10 level moves by
# at least this (about a 20% rise).
SIG = 0.08
# A spike's peak must stand this far above the levels around it.
SPIKE_PEAK = 0.18
SPIKE_DROP = 0.15
# The after-level must be this close to the before-level for a spike.
SPIKE_RETURN = 0.20


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - pos) + s[hi] * (pos - lo)


def _med3(xs):
    """Running median, window 3 (endpoints use a window of 2)."""
    n = len(xs)
    out = []
    for i in range(n):
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        out.append(_median(xs[lo:hi]))
    return out


def _onset_mid(ta, dep):
    if dep > 0:
        return 0.5 * (ta[dep - 1] + ta[dep])
    return ta[dep]


def classify(t, v):
    n = len(t)
    if n == 0:
        return {"label": "insufficient_data", "onset_time": None}
    lv = [math.log10(x) if x > 0 else -12.0 for x in v]

    # ---- active vs inactive ----
    op = _quantile(v, 0.75)
    if op <= 0:
        op = max(v) if v else 1.0
    thresh = FLOOR_FRAC * op
    low = [x < thresh for x in v]
    active = [True] * n
    i = 0
    while i < n:
        if not low[i]:
            i += 1
            continue
        j = i
        while j < n and low[j]:
            j += 1
        if j - i >= 2:
            for k in range(i, j):
                active[k] = False
        i = j
    ta = [t[k] for k in range(n) if active[k]]
    la = [lv[k] for k in range(n) if active[k]]
    na = len(ta)
    if na == 0:
        return {"label": "insufficient_data", "onset_time": None}

    # ---- rules A / B ----
    if na < 15:
        return {"label": "insufficient_data", "onset_time": None}
    if ta[-1] - ta[0] < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    ls = _med3(la)

    # ---- spike check (peak-anchored, local) ----
    # A genuine spike peaks well above the level before it and recovers
    # toward that level by the end. The peak must sit well inside the
    # series (a brief raise at the very start is a restart transient,
    # not a spike) and the elevation must be multi-reading.
    peak = max(ls)
    p = ls.index(peak)
    k = max(8, na // 4)
    end_level = _median(ls[-k:])
    if 10 <= p <= na - 4 and ta[p] - ta[0] >= 10.0:
        pre = _median(ls[max(0, p - 15):max(1, p - 3)])
        if (peak - pre >= SPIKE_PEAK and peak - end_level >= SPIKE_DROP
                and abs(end_level - pre) <= SPIKE_RETURN):
            # onset: where the rise to the peak begins
            thr = pre + 0.3 * (peak - pre)
            dep = p
            for i in range(max(0, p - 15), p + 1):
                if ls[i] > thr:
                    dep = i
                    break
            return {"label": "spike_recovery",
                    "onset_time": _onset_mid(ta, dep)}

    # ---- levels for rise / step / no_change ----
    # Baseline: a low quantile of the first half, so a brief restart
    # transient at the start cannot inflate it. End: median of the tail.
    half = max(6, na // 2)
    base = _quantile(ls[:half], 0.25)
    end = end_level
    rise_end = end - base

    if rise_end < SIG:
        return {"label": "no_change", "onset_time": None}

    # ---- sustained rise vs step: is the tail still climbing? ----
    m = max(6, na // 7)
    seg_t = ta[-m:]
    seg_v = ls[-m:]
    span = seg_t[-1] - seg_t[0]
    climb = 0.0
    if span > 0:
        mt = sum(seg_t) / m
        mv = sum(seg_v) / m
        num = sum((a - mt) * (b - mv) for a, b in zip(seg_t, seg_v))
        den = sum((a - mt) ** 2 for a in seg_t)
        slope = num / den if den else 0.0
        climb = slope * span
    is_rise = climb >= 0.10

    # ---- rule C + onset: first SUSTAINED crossing above the threshold ----
    # A lone wiggle above the line does not count: the next several
    # readings must stay above it, so a restart transient (which decays
    # back within a few readings) or a noisy patch before the real
    # departure cannot trigger an early onset. Crossings that fail the
    # test are skipped and the search continues.
    # The line sits low (10% of the rise) for a gradual rise, so the
    # start of the climb is caught; it sits at the midpoint (50%) for a
    # step, so pre-step noise below the new plateau cannot trigger it.
    thr = base + (0.1 if is_rise else 0.5) * rise_end
    dep = None
    i = 0
    while i < na:
        if ls[i] > thr:
            nxt = ls[i + 1:i + 11]
            if len(nxt) >= 3 and all(x > thr for x in nxt):
                dep = i
                break
            i += 1
            continue
        i += 1
    if dep is None:
        # No sustained departure. A tail-only departure (rule C) is a
        # final run of 2-5 elevated readings with under 7 days from its
        # midpoint to the end: too little to confirm.
        j = -1
        for i in range(na):
            if ls[i] <= thr:
                j = i
        tail = ls[j + 1:]
        if 2 <= len(tail) <= 5 and all(x > thr for x in tail):
            mid = _onset_mid(ta, j + 1) if j + 1 < na else ta[-1]
            if ta[-1] - mid < 7.0:
                return {"label": "insufficient_data", "onset_time": None}
        return {"label": "no_change", "onset_time": None}
    tail_elev = sum(1 for x in ls[dep:] if x > thr)
    if 2 <= tail_elev <= 5:
        mid = _onset_mid(ta, dep)
        if ta[-1] - mid < 7.0:
            return {"label": "insufficient_data", "onset_time": None}

    onset = _onset_mid(ta, dep)
    if is_rise:
        return {"label": "sustained_rise", "onset_time": onset}
    return {"label": "step_stable", "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        result = classify(data["timestamps"], data["values"])
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
