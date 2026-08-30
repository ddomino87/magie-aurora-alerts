#!/usr/bin/env python3
"""
ovation_hindcast.py — run the MagIE OVATION advance-warning module for PAST storms.

Based on ovation_forecast_alerts.py (D. Morosan / D. Dominovic). This version:
  * reads Kp from a FILE (archived SWPC 3-day forecast, or a CSV of Kp values)
    instead of fetching today's live forecast;
  * takes the run time from the command line instead of datetime.utcnow(),
    so the look-ahead window and day-of-year are historically correct;
  * optionally plots the Europe/global aurora maps for past dates (--plot);
  * records the aurora probability at EVERY station and time step to a CSV,
    ready for verify_alerts.py. No threshold is applied here — thresholds
    are applied later by verify_alerts.py, which is what allows Table 5's
    threshold scan.

SETUP
  Place this file in the same folder as ovation_forecast_alerts.py (the
  OVATION folder containing season_epoch.py, mag2geo.py, etc.), and check
  the three paths just below match your machine.

USAGE
  # From an archived SWPC 3-day forecast file (as issued at the time):
  python ovation_hindcast.py --kp-file 3day_forecast_20240509.txt \
      --format swpc --run-time "2024-05-09 12:00" --out alerts_may2024.csv

  # From a CSV of Kp values (e.g. observed Kp from GFZ, 'perfect forecast' run):
  python ovation_hindcast.py --kp-file kp_may2024.csv \
      --format csv --run-time "2024-05-09 12:00" --out alerts_may2024_perfect.csv

  # Longer window (e.g. cover a whole 3-day forecast in one run):
  python ovation_hindcast.py --kp-file ... --run-time ... --window 72

  # Produce aurora MAPS for a past storm (e.g. the May 2024 superstorm peak):
  python ovation_hindcast.py --kp-file kp_may2024.csv --format csv \
      --run-time "2024-05-10 12:00" --window 36 --plot --plot-dir ./maps_may2024
  # --plot needs Basemap and custom_cmap.py, exactly as the operational script does.

  The CSV format for --format csv is:
        time,kp
        2024-05-09 12:00,3
        2024-05-09 15:00,4
    (times are the START of each 3-hour UT interval)

  For the dissertation's 12-hour evaluation, run once per archived forecast
  issue (e.g. once per day of the storm window) with --window 12, then
  concatenate the CSVs. For a quick single-storm look, one run with
  --window 72 also works.
"""

import argparse
import csv
import datetime
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# PATHS — EDIT THESE to match your machine (same values as in
# ovation_forecast_alerts.py)
# ---------------------------------------------------------------------------
OVATION_DIR = '/Users/dino/Downloads/transfer_432502_files_30c007b6/python_scripts/OVATION'
DMSP_PATH   = OVATION_DIR + '/OP_DMSP_data/'
GUVI_PATH   = OVATION_DIR + '/OP_GUVI_data/'

sys.path.insert(0, OVATION_DIR)

from season_epoch import season_epoch_forecast                     # noqa: E402
from utilities_functions_season_epoch import mlt_bin, mlat_bin     # noqa: E402
from mag2geo import mag2geo                                        # noqa: E402

# ---------------------------------------------------------------------------
# Stations (keep identical to ovation_forecast_alerts.py)
# ---------------------------------------------------------------------------
STATIONS = {
    'Valentia Observatory': (51.93, -10.25),  # primary INTERMAGNET site
    'Birr':                 (53.09,  -7.92),
    'Armagh':               (54.35,  -6.65),
    'Dunsink':              (53.39,  -6.34),
}


# ---------------------------------------------------------------------------
# Kp readers
# ---------------------------------------------------------------------------
def get_kp_swpc_file(path, year):
    """Parse an archived SWPC 3-day forecast text file (same layout as the
    live product at services.swpc.noaa.gov/text/3-day-forecast.txt)."""
    with open(path) as fh:
        data_Kp = fh.read().split('\n')
    month_day = data_Kp[13].split()
    day1 = datetime.datetime(year, datetime.datetime.strptime(month_day[0], '%b').month, int(month_day[1]))
    day2 = datetime.datetime(year, datetime.datetime.strptime(month_day[2], '%b').month, int(month_day[3]))
    day3 = datetime.datetime(year, datetime.datetime.strptime(month_day[4], '%b').month, int(month_day[5]))
    time_Kp, Kp = [], []
    for line in data_Kp[14:22]:
        time_Kp.append(day1 + datetime.timedelta(hours=int(line[0:2])))
        Kp.append(int(line[14:15]))
    for line in data_Kp[14:22]:
        time_Kp.append(day2 + datetime.timedelta(hours=int(line[0:2])))
        Kp.append(int(line[27:28]))
    for line in data_Kp[14:22]:
        time_Kp.append(day3 + datetime.timedelta(hours=int(line[0:2])))
        Kp.append(int(float(line[40:41])))
    return np.array(Kp), time_Kp


def get_kp_csv(path):
    """Read a simple CSV: time,kp — one row per 3-hour interval."""
    time_Kp, Kp = [], []
    with open(path, newline='') as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower().strip(): c for c in reader.fieldnames}
        if 'time' not in cols or 'kp' not in cols:
            sys.exit('CSV needs columns: time,kp')
        for row in reader:
            t = row[cols['time']].strip().replace('T', ' ')
            for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%d %H'):
                try:
                    tt = datetime.datetime.strptime(t, fmt)
                    break
                except ValueError:
                    tt = None
            if tt is None:
                sys.exit(f"Bad time '{t}' (use e.g. 2024-05-09 12:00)")
            time_Kp.append(tt)
            Kp.append(float(row[cols['kp']]))
    return np.array(Kp), time_Kp


# ---------------------------------------------------------------------------
# Core: probability at each station for one forecast step
# ---------------------------------------------------------------------------
NMLT, NMLAT = 96, 160

def station_probabilities(dFdt_value, time_sw):
    """Run the OVATION flux calculation for one time step and return
    {station: probability}. Mirrors the NS==0 branch of the original script."""
    day_of_year = time_sw.timetuple().tm_yday
    je = season_epoch_forecast(DMSP_PATH, GUVI_PATH, dFdt_value, day_of_year)

    # combine aurora types: diffuse x0.5, ions excluded (visual relevance)
    je_combined = je[0, :, :] * 0.5 + je[1, :, :] + je[2, :, :]

    mlt_array, mlat_array, je_array = [], [], []
    power_hemi = 0.
    Re = 6371.   # Earth radius, km
    for i in range(NMLT):
        mlt_real = 0.001 + 0.25 * float(i)
        for j in range(int(NMLAT / 2)):
            mlat_real = 50.001 + 0.5 * float(j)
            ibin = mlt_bin(mlt_real)
            jbin = mlat_bin(mlat_real)
            je1 = je_combined[ibin, jbin]
            je2 = je_combined[ibin, mlat_bin(-mlat_real)]
            jeave = (je1 + je2) / 2.
            if je1 * je2 == 0.:
                jeave = je1 + je2

            # hemispheric power: integrate flux over the cell area (as in the
            # operational pipeline, draw_je.pro line 325 onwards)
            delta_phi = (2. * np.pi / 24.) * 0.25
            theta1 = (90. - mlat_real) * np.pi / 180.
            theta2 = (90. - (mlat_real + 0.5)) * np.pi / 180.
            A_earth = delta_phi * Re * Re * np.abs(np.cos(theta1) - np.cos(theta2))
            power_hemi += 1.e-6 * A_earth * jeave

            mlt_array.append(mlt_real)
            mlat_array.append(mlat_real)
            je_array.append(jeave)

    mlt_array = np.asarray(mlt_array)
    mlat_array = np.asarray(mlat_array)
    je_array = np.asarray(je_array)

    glon, glat = mag2geo(time_sw, mlt_array, mlat_array)

    probs = {}
    for name, (lat, lon) in STATIONS.items():
        idx = np.argmin(np.sqrt((glon - lon) ** 2 + (glat - lat) ** 2))
        probs[name] = float(np.clip(10. + 8 * je_array[idx], 0, 100))
    return probs, glon, glat, je_array, power_hemi



# ---------------------------------------------------------------------------
# Optional map plotting (same rendering as the operational pipeline)
# ---------------------------------------------------------------------------
def plot_map(time_sw, Kp_index, power_hemi, glon, glat, je_array, outdir, tag):
    """Render the NW-Europe stereographic aurora map for one forecast step."""
    import os as _os
    _os.environ.setdefault('PROJ_LIB', '/opt/anaconda3/share/proj/')
    import matplotlib
    matplotlib.use('Agg')                     # no display needed
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    from mpl_toolkits.basemap import Basemap
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    from custom_cmap import make_colormap

    # scaling, identical to ovation_forecast_alerts.py
    aurora_data = 10. + 8 * je_array
    aurora_data = aurora_data - np.min(aurora_data)
    maxval = np.max(aurora_data)
    aurora_data = aurora_data * (aurora_data > 0.1 * maxval)
    aurora_data = 0.8 * aurora_data + aurora_data

    fig = plt.figure(figsize=(11.5, 11.5), clear=True)
    axes = plt.subplot2grid((1, 1), (0, 0))
    map = Basemap(width=6000000, height=4000000, projection='stere',
                  lat_ts=54, lat_0=54, lon_0=-5, ax=axes)
    map.bluemarble()
    map.nightshade(time_sw, ax=axes)
    map.drawmeridians(np.arange(0, 360, 30), color='grey', labels=[0, 1, 0, 0], fontsize=12)
    map.drawparallels(np.arange(0, 90, 30), color='grey')

    xi = np.linspace(-180, 180, 360 * 2)
    yi = np.linspace(0, 90, 90 * 2)
    xi, yi = np.meshgrid(xi, yi)
    zi = griddata((glon, glat), aurora_data, (xi, yi), method='nearest')
    xi, yi = map(xi, yi)

    zi_smooth = gaussian_filter(zi, 3)
    zi_smooth[np.isnan(zi_smooth)] = 0
    zi_edge = zi - zi_smooth * 5
    zi_edge[zi_edge < 1] = 0
    zi = zi_smooth + zi_edge
    zi[zi < 2.5] = np.nan
    zi[zi > 98.5] = 98

    c = colors.ColorConverter().to_rgb
    new_cmap = make_colormap([c('DarkOliveGreen'), c('DarkOliveGreen'), c('Green'), 0.09,
        c('Green'), ('Green'), c('ForestGreen'), 0.14, c('ForestGreen'), c('ForestGreen'),
        c('LimeGreen'), 0.19, c('LimeGreen'), c('LimeGreen'), c('LimeGreen'), c('Lime'),
        c('Lime'), 0.29, c('Lime'), c('LawnGreen'), 0.45, c('LawnGreen'), c('GreenYellow'),
        0.6, c('GreenYellow'), c('Yellow'), 0.64, c('Yellow'), 0.67, c('Yellow'), c('Gold'),
        0.76, c('Gold'), c('Orange'), 0.83, c('Orange'), c('OrangeRed'), 0.92,
        c('OrangeRed'), c('OrangeRed'), c('Red')])
    new_cmap._init()
    alphas = np.linspace(0.45, 1.45, new_cmap.N)
    alphas[alphas > 0.9] = 0.95
    new_cmap._lut[:-3, -1] = alphas

    m = map.contourf(xi, yi, zi, zorder=20, levels=np.arange(2, 99, 0.2),
                     cmap=new_cmap, antialiased=True)

    three_hours = time_sw + datetime.timedelta(hours=3)
    axes.set_title('Aurora hindcast for: ' + time_sw.strftime('%Y-%m-%d %H:%M')
                   + three_hours.strftime('-%H:%M') + ' UTC'
                   + f'   (Kp = {Kp_index:g}, hemispheric power {power_hemi:.0f} GW)', fontsize=15)
    cbax = fig.add_axes([0.15, 0.18, 0.34, 0.02])
    cbax.tick_params(colors='yellow')
    cbar = fig.colorbar(m, cax=cbax, orientation='horizontal')
    cbar.set_ticks([9, 50, 91]); cbar.set_ticklabels(['10%', '50%', '90%'])
    cbar.ax.set_title('Probability of Visible Aurora', color='yellow', fontsize=10, weight='bold')
    fig.set_size_inches(10, 6.7)

    os.makedirs(outdir, exist_ok=True)
    fname = os.path.join(outdir, f'aurora_{tag}_{time_sw:%Y%m%d_%H%M}.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fname



def plot_map_global(time_sw, Kp_index, power_hemi, glon, glat, je_array, outdir, tag):
    """Render the global orthographic (northern hemisphere) view for one step."""
    import os as _os
    _os.environ.setdefault('PROJ_LIB', '/opt/anaconda3/share/proj/')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    from mpl_toolkits.basemap import Basemap
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    from custom_cmap import make_colormap

    aurora_data = 10. + 8 * je_array
    aurora_data = aurora_data - np.min(aurora_data)
    maxval = np.max(aurora_data)
    aurora_data = aurora_data * (aurora_data > 0.1 * maxval)
    aurora_data = 0.8 * aurora_data + aurora_data

    fig = plt.figure(figsize=(11.5, 11.5), clear=True)
    axes = plt.subplot2grid((1, 1), (0, 0))
    map = Basemap(projection='ortho', lat_0=51, lon_0=0, ax=axes)
    map.bluemarble()
    map.nightshade(time_sw, ax=axes)
    map.drawmeridians(np.arange(0, 360, 30), color='grey', labels=[0, 1, 0, 0], fontsize=12)
    map.drawparallels(np.arange(0, 90, 30), color='grey')

    xi = np.linspace(-180, 180, 360 * 2)
    yi = np.linspace(0, 90, 90 * 2)
    xi, yi = np.meshgrid(xi, yi)
    zi = griddata((glon, glat), aurora_data, (xi, yi), method='nearest')
    xi, yi = map(xi, yi)

    zi_smooth = gaussian_filter(zi, 3)
    zi_smooth[np.isnan(zi_smooth)] = 0
    zi_edge = zi - zi_smooth * 5
    zi_edge[zi_edge < 1] = 0
    zi = zi_smooth + zi_edge
    zi[zi < 2.5] = np.nan
    zi[zi > 98.5] = 98

    c = colors.ColorConverter().to_rgb
    new_cmap = make_colormap([c('DarkOliveGreen'), c('DarkOliveGreen'), c('Green'), 0.09,
        c('Green'), ('Green'), c('ForestGreen'), 0.14, c('ForestGreen'), c('ForestGreen'),
        c('LimeGreen'), 0.19, c('LimeGreen'), c('LimeGreen'), c('LimeGreen'), c('Lime'),
        c('Lime'), 0.29, c('Lime'), c('LawnGreen'), 0.45, c('LawnGreen'), c('GreenYellow'),
        0.6, c('GreenYellow'), c('Yellow'), 0.64, c('Yellow'), 0.67, c('Yellow'), c('Gold'),
        0.76, c('Gold'), c('Orange'), 0.83, c('Orange'), c('OrangeRed'), 0.92,
        c('OrangeRed'), c('OrangeRed'), c('Red')])
    new_cmap._init()
    alphas = np.linspace(0.45, 1.45, new_cmap.N)
    alphas[alphas > 0.9] = 0.95
    new_cmap._lut[:-3, -1] = alphas

    m = map.contourf(xi, yi, zi, zorder=20, levels=np.arange(2, 99, 0.2),
                     cmap=new_cmap, antialiased=True)

    three_hours = time_sw + datetime.timedelta(hours=3)
    axes.text(7.5e6, -500000, 'Hindcast for: ' + time_sw.strftime('%Y-%m-%d %H:%M')
              + three_hours.strftime('-%H:%M') + ' UTC', fontsize=16)
    axes.text(150000, 1.29e7, 'Ovation Model Aurora Hindcast', fontsize=16)
    axes.text(150000, 1.255e7, 'Kp Index: ' + str(Kp_index), fontsize=16)
    axes.text(9e6, 1.29e7, 'Hemispheric Power: %.1f GW' % power_hemi, fontsize=16)
    axes.text(9e6, 1.255e7, 'Typical values: 5 to 150 GW', fontsize=16)
    fig.set_size_inches(10, 10)
    cbax = fig.add_axes([0.14, 0.08, 0.34, 0.02])
    cbar = fig.colorbar(m, cax=cbax, orientation='horizontal')
    cbar.set_ticks([9, 50, 91]); cbar.set_ticklabels(['10%', '50%', '90%'])

    os.makedirs(outdir, exist_ok=True)
    fname = os.path.join(outdir, f'aurora_global_{tag}_{time_sw:%Y%m%d_%H%M}.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fname


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Hindcast the MagIE OVATION advance-warning module.')
    ap.add_argument('--kp-file', required=True, help='Archived SWPC forecast text file, or CSV of time,kp')
    ap.add_argument('--format', choices=['swpc', 'csv'], default='swpc', help='Input file format (default swpc)')
    ap.add_argument('--run-time', required=True,
                    help='Historical run time, UT, e.g. "2024-05-09 12:00" (start of look-ahead window)')
    ap.add_argument('--window', type=float, default=12, help='Look-ahead window in hours (default 12)')
    ap.add_argument('--out', default='alerts.csv', help='Output CSV (default alerts.csv)')
    ap.add_argument('--plot', action='store_true',
                    help='Also render the NW-Europe aurora map for each step (needs Basemap + custom_cmap.py)')
    ap.add_argument('--plot-dir', default='./maps',
                    help='Directory for the map PNGs (default ./maps)')
    ap.add_argument('--plot-view', choices=['europe', 'global', 'both'], default='europe',
                    help="Which map(s) to render: NW-Europe stereographic, global orthographic, or both")
    ap.add_argument('--plot-min-prob', type=float, default=0.0,
                    help='Only plot steps where some station exceeds this probability (default 0 = plot all)')
    args = ap.parse_args()

    run_time = datetime.datetime.strptime(args.run_time.replace('T', ' '), '%Y-%m-%d %H:%M')

    if args.format == 'swpc':
        Kp, time_Kp = get_kp_swpc_file(args.kp_file, run_time.year)
    else:
        Kp, time_Kp = get_kp_csv(args.kp_file)

    # Kp -> solar wind driving (same empirical polynomial as the live pipeline)
    dFdt = 800 - 224 * Kp + 1154 * Kp**2 - 124 * Kp**3 + 20 * Kp**4

    print(f'Run time : {run_time:%Y-%m-%d %H:%M} UT   window: next {args.window:g} h')
    print(f'Kp steps : {len(Kp)} from file {args.kp_file}')

    rows = []
    for k in range(len(Kp)):
        time_sw = time_Kp[k]
        hours_ahead = (time_sw - run_time).total_seconds() / 3600.
        if not (0 <= hours_ahead <= args.window):
            continue
        probs, glon, glat, je_array, power_hemi = station_probabilities(dFdt[k], time_sw)
        for name, prob in probs.items():
            rows.append((time_sw.strftime('%Y-%m-%d %H:%M'), name, f'{prob:.1f}', Kp[k]))
        top = max(probs, key=probs.get)
        line = f'  {time_sw:%Y-%m-%d %H:%M} UT  Kp={Kp[k]:g}  max prob: {probs[top]:5.1f}% at {top}'

        line += f'  HP={power_hemi:.0f} GW'
        if args.plot and probs[top] >= args.plot_min_prob:
            made = []
            for view in (['europe', 'global'] if args.plot_view == 'both' else [args.plot_view]):
                try:
                    fn = (plot_map if view == 'europe' else plot_map_global)(
                        time_sw, Kp[k], power_hemi, glon, glat, je_array,
                        args.plot_dir, 'hindcast')
                    made.append(os.path.basename(fn))
                except Exception as exc:
                    made.append(f'[{view} plot failed: {exc}]')
            line += '   -> ' + ', '.join(made)
        print(line)

    with open(args.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['time', 'station', 'probability', 'kp'])
        w.writerows(rows)
    print(f'\nWrote {len(rows)} rows to {args.out}')
    print('Next: python verify_alerts.py --alerts', args.out,
          '--k <station K CSV> --station "Valentia Observatory"  (or Dunsink)')


if __name__ == '__main__':
    main()
