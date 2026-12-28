"""Fetch the latest OIS curves and Bank Rate, and write dashboard.html.

Run from this folder whenever you want fresh data:

    env/bin/python build_dashboard.py

The Bank of England usually publishes each curve on the next working day.

To write the page somewhere else, add a path: build_dashboard.py site/index.html
"""

import base64
import io
import json
import re
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
BOE = 'https://www.bankofengland.co.uk'
CURVE_ZIPS = ['oisddata.zip', 'latest-yield-curve-data.zip']  # history, current month
BANK_RATE_URL = f'{BOE}/boeapps/database/Bank-Rate.asp'
HEADERS = {'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                         '(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'}

ERROR_LEVELS = [50, 80, 90]  # % of past forecasts that fall inside the range
MISSING = -32768  # rates are stored as scaled int16, with this marking gaps


def fetch(url):
    r = requests.get(url, headers=HEADERS, timeout=120)
    r.raise_for_status()
    return r


def load_bank_rate():
    """Bank Rate changes. The page's CSV button exports this same table in the browser."""
    pattern = (r'<td[^>]*>\s*(\d{1,2} \w{3} \d{2})\s*</td>\s*'
               r'<td[^>]*>\s*([\d.]+)\s*</td>')
    rows = re.findall(pattern, fetch(BANK_RATE_URL).text)
    if len(rows) < 200:
        raise RuntimeError(f'Only found {len(rows)} Bank Rate changes: has the page layout changed?')
    changes = {}
    for day, rate in rows:
        head, yy = day.rsplit(' ', 1)
        century = '19' if int(yy) >= 75 else '20'  # the table starts in January 1975
        changes[pd.to_datetime(f'{head} {century}{yy}', format='%d %b %Y')] = float(rate)
    return pd.Series(changes).sort_index()


def read_curve_sheet(raw):
    """Return (is_monthly, curve) with one row per day and maturities in months as columns."""
    labels = raw[0].astype(str).str.strip()
    monthly = (labels == 'months:').any()
    header = labels[labels == ('months:' if monthly else 'years:')].index[0]
    maturities = pd.to_numeric(raw.loc[header], errors='coerce').drop(0).dropna()

    body = raw.loc[header + 1:]
    body = body.set_index(pd.to_datetime(body[0], errors='coerce', format='%Y-%m-%d %H:%M:%S'))
    body = body[body.index.notna()][maturities.index].apply(pd.to_numeric, errors='coerce')
    body.columns = [int(round(m if monthly else m * 12)) for m in maturities]
    return monthly, body.dropna()


def load_curves():
    parts = {}
    for name in CURVE_ZIPS:
        content = fetch(f'{BOE}/-/media/boe/files/statistics/yield-curves/{name}').content
        archive = zipfile.ZipFile(io.BytesIO(content))
        for member in archive.namelist():
            if not Path(member).name.startswith('OIS daily data'):
                continue
            print('  reading', member)
            sheets = pd.read_excel(io.BytesIO(archive.read(member)), sheet_name=None, header=None)
            for title, raw in sheets.items():
                kind = 'spot' if 'spot' in title else 'fwd' if 'fwd' in title else None
                if kind:
                    monthly, curve = read_curve_sheet(raw)
                    parts.setdefault((kind, monthly), []).append(curve)

    curves = {}
    for key, frames in parts.items():
        curve = pd.concat(frames).sort_index()
        curves[key] = curve[~curve.index.duplicated(keep='last')]
    return curves


def forecast_errors(forwards, daily_bank_rate):
    """Quantiles of |forward - actual Bank Rate|, by months ahead."""
    rows = []
    for months in forwards.columns:
        target = forwards.index + pd.DateOffset(months=months)
        known = target <= daily_bank_rate.index.max()
        actual = daily_bank_rate.reindex(target[known]).to_numpy()
        error = np.abs(forwards.loc[known, months].to_numpy() - actual)
        rows.append(np.quantile(error, [level / 100 for level in ERROR_LEVELS]))
    return {str(level): [round(float(r[i]), 4) for r in rows]
            for i, level in enumerate(ERROR_LEVELS)}


def pack(frame, scale):
    values = np.nan_to_num(np.round(frame.to_numpy(dtype=float) * scale), nan=MISSING)
    return base64.b64encode(values.astype('<i2').tobytes()).decode()


def day_number(stamp):
    return (pd.Timestamp(stamp) - pd.Timestamp('1970-01-01')).days


def main():
    warnings.filterwarnings('ignore', module='openpyxl')
    today = pd.Timestamp.today().normalize()

    print('Fetching Bank Rate')
    changes = load_bank_rate()
    daily_bank_rate = changes.reindex(pd.date_range(changes.index.min(), today), method='ffill')

    print('Fetching OIS curves')
    curves = load_curves()
    short = curves['fwd', True][list(range(1, 61))]
    long = curves['fwd', False]
    long = long[[m for m in long.columns if m > 60]].reindex(short.index)
    spot = pd.concat([curves['spot', True][[24, 60]],
                      curves['spot', False][[120, 300]]], axis=1).reindex(short.index)
    forwards = pd.concat([short, long], axis=1)

    scale = int(32000 / max(forwards.abs().max().max(), spot.abs().max().max()))

    data = {
        'built': day_number(today),
        'scale': scale,
        'missing': MISSING,
        'days': [day_number(d) for d in short.index],
        'months': [int(m) for m in forwards.columns],
        'forwards': pack(forwards, scale),
        'spot': pack(spot, scale),
        'bankRate': [[day_number(d), r] for d, r in changes.items()],
        'errors': forecast_errors(short, daily_bank_rate),
    }
    template = (HERE / 'dashboard_template.html').read_text(encoding='utf-8')
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / 'dashboard.html'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace('/*DATA*/null', json.dumps(data, separators=(',', ':'))),
                   encoding='utf-8')

    print(f'\nCurves: {len(short):,} days, {short.index.min():%d %b %Y} to {short.index.max():%d %b %Y}')
    print(f'Bank Rate: {changes.iloc[-1]:.2f}% since {changes.index[-1]:%d %b %Y}')
    print(f'Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
