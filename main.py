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
     reading is a sensor glitch and still counts as active; a short run
     of low readings is an inactive period. A LONG run of low readings
     is a regime (a baseline before a large step), not inactivity, so
     it stays active; only a run whose values sit near an absolute
     floor (100x below the operating level) is inactive regardless of
     length.
  2. Rules A / B: < 15 active readings, or an active span < 14 days,
     is insufficient_data, regardless of shape.
  3. Rule C: a departure seen only in the last 2-5 elevated active
     readings, with under 7 days from the departure midpoint to the
     end, and no earlier sustained elevation, is insufficient_data
     (too little to confirm). Checked before the spike and rise logic,
     because a tail-only departure leaves the end level at baseline.
  4. A running median (window 3) over the active log-values removes
     isolated glitches for level analysis.
  5. Spike first: a peak that stands well above the levels just before
     and just after it, with the after-level back near the before-level,
     is a spike_recovery; its onset is where the rise to the peak begins.
  6. Otherwise a sustained end elevation is a rise or a step. The
     onset is where the level first crosses a low line above baseline
     (base + a small fixed log increment, capped at 10% of the total
     rise for a gradual rise; the midpoint for a step), sustained for
     the next several readings, so the start of a slow climb is caught
     instead of a point far up the slope. A still-climbing tail means
     sustained_rise, a flat tail step_stable.
  7. Onset = midpoint between the last pre-departure active reading
     and the first elevated one (the true onset may fall in a gap).
"""
import json
import math
import os

# A reading is "low" (floor / inactive) when it is this far below the
# operating level (75th percentile of the values).
FLOOR_FRAC = 0.2
# A low run this long is a regime (a baseline), not an inactive period,
# unless its values sit near an absolute floor (see FLOOR_ABS).
LONG_RUN = 30
# A low run is inactive regardless of length when every value in it is
# this far below the operating level (a true sensor floor).
FLOOR_ABS = 0.01
# A sustained end elevation is significant when the log10 level moves by
# at least this (about a 20% rise).
SIG = 0.08
# Onset line for a gradual rise: base plus this log10 increment (about a
# 2% rise), so the start of a slow climb is caught. Capped at 10% of the
# total rise, so a small rise uses an even lower line. Raised above the
# baseline noise (a multiple of the first quarter's robust spread), so a
# noisy baseline cannot trigger an early onset.
ONSET_INC = 0.01
ONSET_NOISE_MULT = 6.0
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
    # A low run is inactive when it is short, or when its values sit near
    # an absolute floor. A long run at a consistent level is a regime
    # (e.g. the baseline before a large step) and stays active: deleting
    # it would erase the baseline and make a big step look like no change.
    op = _quantile(v, 0.75)
    if op <= 0:
        op = max(v) if v else 1.0
    thresh = FLOOR_FRAC * op
    floor_abs = FLOOR_ABS * op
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
        run_len = j - i
        run_max = max(v[i:j])
        # A lone low reading is a glitch and stays active; a run is
        # inactive when it is short, or when its values sit near an
        # absolute floor.
        if run_len >= 2 and (run_len < LONG_RUN or run_max < floor_abs):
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

    # ---- baseline (low quantile of the first half) ----
    half = max(6, na // 2)
    base = _quantile(ls[:half], 0.25)

    # ---- rule C (checked first): departure only in the tail ----
    # A trailing run of 2-5 elevated readings, with under 7 days from
    # the departure midpoint to the end and no earlier sustained
    # elevation, is too little to confirm. This must run before the
    # rise logic: with only a few elevated readings the end level stays
    # at baseline, so the rise test below would say no_change.
    elev = base + SIG
    run_start = na
    while run_start > 0 and ls[run_start - 1] > elev:
        run_start -= 1
    run_len = na - run_start
    if 2 <= run_len <= 5 and run_start > 0:
        mid = _onset_mid(ta, run_start)
        if ta[-1] - mid < 7.0:
            # No earlier sustained elevation: no run of >= 3 readings
            # above the line before the tail.
            earlier = False
            c = 0
            for x in ls[:run_start]:
                c = c + 1 if x > elev else 0
                if c >= 3:
                    earlier = True
                    break
            if not earlier:
                return {"label": "insufficient_data", "onset_time": None}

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
    # End: median of the tail.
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
    # The line sits low for a gradual rise (base + a small fixed log
    # increment, at most 10% of the total rise, but above the baseline
    # noise), so the start of a slow climb is caught instead of a point
    # far up the slope, while a noisy baseline cannot trigger an early
    # onset; it sits at the midpoint (50%) for a step, so pre-step noise
    # below the new plateau cannot trigger it.
    if is_rise:
        q = max(6, na // 4)
        bq = ls[:q]
        bmed = _median(bq)
        sigma = 1.4826 * _median([abs(x - bmed) for x in bq])
        thr = base + min(0.1 * rise_end,
                         max(ONSET_INC, ONSET_NOISE_MULT * sigma))
    else:
        thr = base + 0.5 * rise_end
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
