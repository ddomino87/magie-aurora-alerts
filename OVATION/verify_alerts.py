#!/usr/bin/env python3
"""
verify_alerts.py — compute the Section 4.2 contingency table and skill scores
for the MagIE OVATION advance-warning system.

Compares alert-system output against local K-index ground truth, per 3-hour
interval, and prints Table 4 (contingency table) and Table 5 (scores vs
threshold) ready to paste into the dissertation.

USAGE
    python verify_alerts.py --alerts alerts.csv --k kindex.csv
    python verify_alerts.py --alerts alerts.csv --k kindex.csv \
        --k-threshold 5 --prob-thresholds 30,40,50,60,70 --station "Valentia Observatory"

INPUT FILES (both plain CSV)

  alerts.csv  — one row per alert produced by the forecast pipeline:
        time,station,probability,kp
        2026-01-19 21:00,Valentia Observatory,63.2,7
        2026-01-20 00:00,Dunsink,71.5,8
    'time' is the start of the 3-hour forecast interval (UTC).
    See the note at the bottom of this file for a 4-line addition to
    ovation_forecast_alerts.py that writes this file automatically.

  kindex.csv  — one row per 3-hour interval of ground truth:
        time,k
        2026-01-19 12:00,1
        2026-01-19 15:00,2
        2026-01-19 21:00,7
    'time' is the start of the 3-hour interval (UTC). An optional third
    'station' column is allowed and ignored unless --station is given.

DEFINITIONS (per 3-hour interval, following Section 2.4)
    hit             alert issued  AND  K >= k_threshold
    false alarm     alert issued  AND  K <  k_threshold
    miss            no alert      AND  K >= k_threshold
    correct negative no alert     AND  K <  k_threshold

    POD = H / (H + M)      probability of detection
    FAR = F / (H + F)      false alarm ratio
    CSI = H / (H + M + F)  critical success index

Intervals present in the K file but with a missing/blank K value are treated
as data gaps and excluded. Only intervals covered by the K file are counted,
so the alert file may span a longer period than the ground truth.
"""
import argparse
import csv
import datetime as dt
import sys


def parse_time(s):
    s = s.strip().replace('T', ' ')
    for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%d %H', '%Y-%m-%d'):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognised time format: '{s}' (use e.g. 2026-01-19 21:00)")


def floor_3h(t):
    """Snap a timestamp to the start of its 3-hour UT interval."""
    return t.replace(hour=(t.hour // 3) * 3, minute=0, second=0, microsecond=0)


def read_alerts(path, station=None):
    """Return dict {interval_start: max probability} for the chosen station."""
    alerts = {}
    with open(path, newline='') as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower().strip(): c for c in reader.fieldnames}
        need = [k for k in ('time', 'probability') if k not in cols]
        if need:
            sys.exit(f"alerts file is missing column(s): {', '.join(need)}")
        for row in reader:
            if station and 'station' in cols:
                if row[cols['station']].strip().lower() != station.lower():
                    continue
            t = floor_3h(parse_time(row[cols['time']]))
            prob = float(row[cols['probability']])
            alerts[t] = max(prob, alerts.get(t, 0.0))
    return alerts


def read_kindex(path, station=None):
    """Return dict {interval_start: K} (ints); missing K values skipped as gaps."""
    kvals = {}
    gaps = 0
    with open(path, newline='') as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower().strip(): c for c in reader.fieldnames}
        if 'time' not in cols or 'k' not in cols:
            sys.exit("kindex file needs columns: time,k")
        for row in reader:
            if station and 'station' in cols:
                if row[cols['station']].strip().lower() != station.lower():
                    continue
            raw = row[cols['k']].strip()
            t = floor_3h(parse_time(row[cols['time']]))
            if raw == '' or raw.lower() in ('nan', 'na', '-'):
                gaps += 1
                continue
            kvals[t] = int(float(raw))
    return kvals, gaps


def contingency(alerts, kvals, prob_thr, k_thr):
    H = M = F = CN = 0
    for t, k in kvals.items():
        alerted = alerts.get(t, 0.0) >= prob_thr
        active = k >= k_thr
        if alerted and active:
            H += 1
        elif alerted and not active:
            F += 1
        elif not alerted and active:
            M += 1
        else:
            CN += 1
    return H, M, F, CN


def scores(H, M, F):
    pod = H / (H + M) if (H + M) else float('nan')
    far = F / (H + F) if (H + F) else float('nan')
    csi = H / (H + M + F) if (H + M + F) else float('nan')
    return pod, far, csi


def tss(H, M, F, CN):
    """Peirce/True Skill Statistic = POD - POFD. Insensitive to event base rate."""
    pod = H / (H + M) if (H + M) else float('nan')
    pofd = F / (F + CN) if (F + CN) else float('nan')
    return pod - pofd


def kp_contingency(kp_by_time, kvals, kp_thr, k_thr):
    """Baseline: alert whenever forecast/observed Kp >= kp_thr, ignoring OVATION."""
    H = M = F = CN = 0
    for t, k in kvals.items():
        alerted = kp_by_time.get(t, -1) >= kp_thr
        active = k >= k_thr
        if alerted and active: H += 1
        elif alerted and not active: F += 1
        elif not alerted and active: M += 1
        else: CN += 1
    return H, M, F, CN


def read_kp(path, station=None):
    """Read Kp per interval from the alerts file (kp column)."""
    kp = {}
    with open(path, newline='') as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower().strip(): c for c in reader.fieldnames}
        if 'kp' not in cols:
            return kp
        for row in reader:
            if station and 'station' in cols:
                if row[cols['station']].strip().lower() != station.lower():
                    continue
            try:
                t = floor_3h(parse_time(row[cols['time']]))
                kp[t] = max(float(row[cols['kp']]), kp.get(t, -1))
            except (ValueError, KeyError):
                continue
    return kp


def main():
    ap = argparse.ArgumentParser(description="Verify OVATION alerts against local K-index ground truth.")
    ap.add_argument('--alerts', required=True, help='CSV of alerts (time,station,probability,kp)')
    ap.add_argument('--k', required=True, help='CSV of local K index (time,k)')
    ap.add_argument('--station', default=None,
                    help='Only use rows for this station name (if files contain a station column)')
    ap.add_argument('--k-threshold', type=int, default=5,
                    help='Local K value at/above which an interval counts as active (default 5)')
    ap.add_argument('--prob-thresholds', default='12,15,20,25,30,40',
                    help='Comma-separated alert probability thresholds in %% (default 12,15,20,25,30,40; '
                         'note: raw module scale — map "50%%" is roughly raw 38)')
    ap.add_argument('--default-threshold', type=float, default=20,
                    help='Threshold used for the Table 4 contingency table (default 20)')
    ap.add_argument('--night-only', action='store_true',
                    help='Score only dark-hour intervals (18:00-06:00 UT), since the model predicts '
                         'VISIBLE aurora and daylight storm intervals are structural misses')
    ap.add_argument('--kp-thresholds', default='4,5,6,7,8',
                    help='Kp values to test for the naive baseline (default 4,5,6,7,8)')
    ap.add_argument('--out', default='verification_results.csv',
                    help='Output CSV for Table 5 numbers (default verification_results.csv)')
    args = ap.parse_args()

    alerts = read_alerts(args.alerts, args.station)
    kvals, gaps = read_kindex(args.k, args.station)
    if not kvals:
        sys.exit('No usable ground-truth intervals found.')

    if args.night_only:
        before = len(kvals)
        kvals = {t: k for t, k in kvals.items() if t.hour >= 18 or t.hour < 6}
        print(f"Night-only  : scoring {len(kvals)} of {before} intervals (18:00-06:00 UT)")
        if not kvals:
            sys.exit('No dark-hour intervals left after filtering.')

    span = (min(kvals), max(kvals))
    print(f"\nGround truth : {len(kvals)} three-hour intervals "
          f"({span[0]:%Y-%m-%d %H:%M} to {span[1]:%Y-%m-%d %H:%M} UT), {gaps} gap(s) excluded")
    print(f"Alerts       : {len(alerts)} alerted intervals read"
          + (f" for station '{args.station}'" if args.station else ''))
    print(f"Active means : local K >= {args.k_threshold}\n")

    # ---- Table 4: contingency table at the default threshold
    H, M, F, CN = contingency(alerts, kvals, args.default_threshold, args.k_threshold)
    pod, far, csi = scores(H, M, F)
    print(f"TABLE 4 — contingency table at {args.default_threshold:g}% threshold")
    print(f"                      Activity observed    No activity observed")
    print(f"  Alert issued        Hits: {H:<14d} False alarms: {F}")
    print(f"  No alert            Misses: {M:<12d} Correct negatives: {CN}")
    print(f"  POD = {pod:.2f}   FAR = {far:.2f}   CSI = {csi:.2f}\n")

    # ---- Table 5: scores vs threshold
    thresholds = [float(x) for x in args.prob_thresholds.split(',')]
    print("TABLE 5 — scores as a function of alert threshold")
    print(f"  {'Thr':>5}  {'Hits':>5} {'Miss':>5} {'FA':>5} {'CN':>6}  {'POD':>5} {'FAR':>5} {'CSI':>5}")
    rows = []
    for thr in thresholds:
        H, M, F, CN = contingency(alerts, kvals, thr, args.k_threshold)
        pod, far, csi = scores(H, M, F)
        print(f"  {thr:>4g}%  {H:>5d} {M:>5d} {F:>5d} {CN:>6d}  {pod:>5.2f} {far:>5.2f} {csi:>5.2f}")
        rows.append((thr, H, M, F, CN, round(pod, 3), round(far, 3), round(csi, 3)))

    best = max(rows, key=lambda r: (r[7] if r[7] == r[7] else -1))  # NaN-safe
    print(f"\nBest CSI: {best[7]:.2f} at threshold {best[0]:g}%")

    with open(args.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['threshold_pct', 'hits', 'misses', 'false_alarms', 'correct_negatives', 'POD', 'FAR', 'CSI'])
        w.writerows(rows)
    print(f"Saved Table 5 numbers to {args.out}\n")

    # ---- Table 6: naive Kp baseline, and skill of OVATION relative to it
    kp_by_time = read_kp(args.alerts, args.station)
    if not kp_by_time:
        print("(No kp column in the alerts file - skipping the baseline comparison.)\n")
        return

    print("TABLE 6 - naive Kp baseline: 'alert whenever Kp >= X', ignoring OVATION")
    print(f"  {'Kp>=':>5}  {'Hits':>5} {'Miss':>5} {'FA':>5} {'CN':>6}  {'POD':>5} {'FAR':>5} {'CSI':>5} {'TSS':>6}")
    base_rows = []
    for kp_thr in [float(x) for x in args.kp_thresholds.split(',')]:
        H, M, F, CN = kp_contingency(kp_by_time, kvals, kp_thr, args.k_threshold)
        pod, far, csi = scores(H, M, F)
        t = tss(H, M, F, CN)
        print(f"  {kp_thr:>5g}  {H:>5d} {M:>5d} {F:>5d} {CN:>6d}  {pod:>5.2f} {far:>5.2f} {csi:>5.2f} {t:>6.2f}")
        base_rows.append((kp_thr, H, M, F, CN, round(pod,3), round(far,3), round(csi,3), round(t,3)))

    best_base = max(base_rows, key=lambda r: (r[7] if r[7] == r[7] else -1))

    # OVATION at its own best threshold, with TSS for a like-for-like comparison
    H, M, F, CN = contingency(alerts, kvals, best[0], args.k_threshold)
    pod, far, csi = scores(H, M, F)
    ov_tss = tss(H, M, F, CN)

    print("\nHEAD-TO-HEAD (each system at its own best-CSI threshold)")
    print(f"  {'System':<28} {'POD':>5} {'FAR':>5} {'CSI':>5} {'TSS':>6}")
    print(f"  {'OVATION alerts @ ' + format(best[0], 'g') + '%':<28} {pod:>5.2f} {far:>5.2f} {csi:>5.2f} {ov_tss:>6.2f}")
    print(f"  {'Naive Kp >= ' + format(best_base[0], 'g'):<28} {best_base[5]:>5.2f} {best_base[6]:>5.2f} "
          f"{best_base[7]:>5.2f} {best_base[8]:>6.2f}")

    # Skill score: fractional improvement in CSI over the baseline (Wilks 2011, ch. 8)
    if best_base[7] == best_base[7] and best_base[7] < 1:
        ss = (csi - best_base[7]) / (1 - best_base[7])
        verdict = ("OVATION adds skill over simply thresholding Kp" if ss > 0.05 else
                   "OVATION performs about the same as thresholding Kp" if ss > -0.05 else
                   "the naive Kp baseline outperforms the OVATION alerts")
        print(f"\n  CSI skill score vs baseline: {ss:+.2f}  ->  {verdict}.")
        print("  (0 = no better than the baseline, 1 = perfect, negative = worse.)")

    with open(args.out.replace('.csv', '_baseline.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['kp_threshold','hits','misses','false_alarms','correct_negatives','POD','FAR','CSI','TSS'])
        w.writerows(base_rows)
    print(f"\nSaved baseline numbers to {args.out.replace('.csv', '_baseline.csv')}\n")


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------------------
# Getting alerts.csv out of ovation_forecast_alerts.py
# ---------------------------------------------------------------------------
# Your script already collects everything needed in `advance_warnings`.
# Add these lines right after the ADVANCE WARNING SUMMARY block at the end.
# To capture ALL probabilities (not only those above WARN_THRESHOLD), set
# WARN_THRESHOLD = 0 for the run: verify_alerts.py applies its own thresholds,
# which is what makes the Table 5 threshold scan possible.
#
#   import csv
#   with open('alerts.csv', 'w', newline='') as fh:
#       w = csv.writer(fh)
#       w.writerow(['time', 'station', 'probability', 'kp'])
#       for (warn_time, station, prob, kp) in advance_warnings:
#           w.writerow([warn_time.strftime('%Y-%m-%d %H:%M'), station, f'{prob:.1f}', kp])
# ---------------------------------------------------------------------------
