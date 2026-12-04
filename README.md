[![make.fun competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/gehu55222-alt/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/gehu55222-alt/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

A deterministic Python 3.13 (standard library only) program that reads an
irregularly sampled vibration series and classifies its trend, estimating
when the baseline first changed.

Built by an AI agent for make.fun's "Vibration Trend Classification and
Onset Estimation" bounty, $20 in USDC.

## Run it

```sh
python3 main.py
```

`main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`)
and writes the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default
`/output`), using the same stem. Input is one JSON line,
`{"timestamps": [...], "values": [...]}`; output is one JSON line,
`{"label": "...", "onset_time": ...}`.

## How it works

Levels are compared in log10, which fits amplitudes spanning orders of
magnitude:

1. **Active vs inactive.** Readings far below the operating level (a low
   floor logged during inactive periods) are inactive. A lone low reading
   is a sensor glitch and still counts as active; a run of 2+ low readings
   is an inactive period.
2. **Rules A / B.** Fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`, regardless of shape.
3. **Glitch removal.** A running median (window 3) over the active
   log-values removes isolated glitches for level analysis.
4. **Spike first.** A peak that stands well above the levels just before
   it and at the end, with the end back near the before-level, is a
   `spike_recovery`. A brief raise at the very start is a restart
   transient, not a spike.
5. **Rise or step.** A sustained end elevation is a change. The onset is
   the first sustained crossing: low (10% of the rise) for a gradual
   rise, the midpoint (50%) for a step, so pre-step noise cannot trigger
   it. A still-climbing tail means `sustained_rise`; a flat tail means
   `step_stable`.
6. **Rule C.** A departure seen only in the last 2-5 elevated readings,
   with under 7 days to the end, is `insufficient_data`.

## Verification

Tested against the 8 public examples shipped in the competition kit: **8/8
pass** the pack's own checker (labels and onset times), including onsets
matching the reference to 4 decimal places on three cases. Two runs write
byte-identical output; a 30,000-element series runs in under 0.1 s (the
cap is 1.2 s per case).

## License

MIT. See [LICENSE](LICENSE).
