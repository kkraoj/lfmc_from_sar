"""Export CONUS SM-binned L8 + S1 composites matching the c02_cache_retrain2026 training-pipeline logic.

Each TIF represents a single 15-day SM bin, using MEAN composite over the bin,
with the same cloud masks as the training cache. Date label = SM bin END date
(e.g., 2023-04-15 TIF = April 1-15 window, which training labels as 2023-04-15).

L8: LANDSAT/LC08/C02/T1_L2, bands SR_B2-B6 as RAW DN (no reflectance scaling),
QA_PIXEL mask bits 1/3/4/5, MEAN of unmasked pixels over the bin.

S1: COPERNICUS/S1_GRD IW/ASCENDING/VV+VH, MEAN in linear power space then
convert to dB for storage (to match per-obs dB values in cache which were
averaged in dB — small bias but keeps equivalence; TODO: verify).

Output: GCS inputs_250m_c02_match/YYYY-MM-DD_{cloudsnowfree_l8,sar}.tif
where YYYY-MM-DD is the SM bin END date.
"""
import ee, time, argparse
import pandas as pd
from pandas.tseries.offsets import DateOffset
from datetime import date

KEY = '/oak/stanford/groups/konings/projects/rao_2020/code/env/gcp_service_account.json'
SVC = 'lfmc-103@project-3af726f4-b7ec-4b39-ae4.iam.gserviceaccount.com'
ee.Initialize(credentials=ee.ServiceAccountCredentials(SVC, KEY))

ROI = ee.FeatureCollection('users/kkraoj/west_usa')


def qa_bit(image, bit):
    return image.select('QA_PIXEL').bitwiseAnd(1 << bit).eq(0)


def mask_l8(image):
    """Match training cache: mask QA_PIXEL bits 1 (dilated cloud), 3 (cloud), 4 (shadow), 5 (snow)."""
    m = qa_bit(image, 1).And(qa_bit(image, 3)).And(qa_bit(image, 4)).And(qa_bit(image, 5))
    return image.updateMask(m).addBands(image.metadata('system:time_start'))


def sm_bin_window(end_date):
    """Return (start_date, end_date_exclusive) for the SM bin ending at end_date.
    If end_date.day == 15: window = YYYY-MM-01 to YYYY-MM-16 (first half).
    If end_date is end-of-month: window = YYYY-MM-16 to YYYY-MM-(end+1) (second half)."""
    d = pd.Timestamp(end_date)
    if d.day == 15:
        return d.replace(day=1).strftime('%Y-%m-%d'), d.replace(day=16).strftime('%Y-%m-%d')
    # end of month: start day 16
    start = d.replace(day=16)
    end_excl = (d + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    return start.strftime('%Y-%m-%d'), end_excl


def export_date(end_date, bucket):
    """Submit L8 + S1 exports for the SM bin ending at end_date."""
    start, end_excl = sm_bin_window(end_date)
    print(f'  SM bin: {start} to {end_excl} (label {end_date})')

    # L8: C02 T1_L2 SR, apply QA mask, take MEAN of DN values across bin
    l8_coll = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
               .filterDate(start, end_excl)
               .filterBounds(ROI)
               .select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'QA_PIXEL'])
               .map(mask_l8))
    # mean composite of raw DN (training physical_validity() will scale)
    l8_mean = (l8_coll
               .select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6'])
               .mean()
               .rename(['blue', 'green', 'red', 'nir', 'swir'])
               .clip(ROI))

    # S1: IW/ASC/VV+VH, MEAN of dB values across bin
    # The training cache stores per-obs dB values and takes mean in dB.
    # GEE S1_GRD stores values already converted to dB, so .mean() is in dB space.
    s1_coll = (ee.ImageCollection('COPERNICUS/S1_GRD')
               .filterDate(start, end_excl)
               .filterBounds(ROI)
               .filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING'))
               .filter(ee.Filter.eq('instrumentMode', 'IW'))
               .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
               .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
               .select(['VV', 'VH']))
    s1_mean = s1_coll.mean().rename(['vv', 'vh']).clip(ROI)

    desc_l8 = f'{end_date}_cloudsnowfree_l8_c02match'
    task_l8 = ee.batch.Export.image.toCloudStorage(
        image=l8_mean,
        description=desc_l8,
        bucket=bucket,
        fileNamePrefix=f'inputs_250m_c02_match/{end_date}_cloudsnowfree_l8',
        scale=250,
        region=ROI.geometry().bounds(),
        maxPixels=1e11,
        fileFormat='GeoTIFF',
    )
    task_l8.start()

    desc_s1 = f'{end_date}_sar_c02match'
    task_s1 = ee.batch.Export.image.toCloudStorage(
        image=s1_mean,
        description=desc_s1,
        bucket=bucket,
        fileNamePrefix=f'inputs_250m_c02_match/{end_date}_sar',
        scale=250,
        region=ROI.geometry().bounds(),
        maxPixels=1e11,
        fileFormat='GeoTIFF',
    )
    task_s1.start()
    return [desc_l8, desc_s1]


def poll(descriptions, interval=30):
    submitted_at = int(time.time() * 1000) - 10 * 60 * 1000
    pending = set(descriptions); seen = set(); failed = []
    while pending:
        tasks = ee.data.getTaskList()
        latest = {}
        for t in tasks:
            d = t.get('description')
            if d not in pending: continue
            ts = t.get('creation_timestamp_ms', 0)
            if ts < submitted_at: continue
            if d not in latest or latest[d].get('creation_timestamp_ms', 0) < ts:
                latest[d] = t
        for d, t in latest.items():
            s = t['state']
            if s in ('COMPLETED', 'FAILED', 'CANCELLED') and d not in seen:
                err = t.get('error_message', '')
                print(f"  Task {d}: {s}{' — '+err if err else ''}")
                if s != 'COMPLETED': failed.append(f"{d}: {s}")
                pending.discard(d); seen.add(d)
        if pending:
            print(f'  {len(pending)} still running...')
            time.sleep(interval)
    if failed:
        raise RuntimeError('; '.join(failed))
    print('[INFO] All tasks finished.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--year', type=int)
    g.add_argument('--dates', nargs='+', help='SM bin END dates: YYYY-MM-15 or YYYY-MM-{28,29,30,31}')
    ap.add_argument('--bucket', default='lfmc-inputs')
    ap.add_argument('--poll', action='store_true')
    args = ap.parse_args()

    if args.year:
        today = date.today().strftime('%Y-%m-%d')
        dates = []
        for month in range(1, 13):
            d15 = f'{args.year}-{month:02d}-15'
            if d15 <= today: dates.append(d15)
            # end of month (28/30/31)
            d_eom = (pd.Timestamp(f'{args.year}-{month:02d}-01') + pd.offsets.MonthEnd(0)).strftime('%Y-%m-%d')
            if d_eom <= today: dates.append(d_eom)
    else:
        dates = args.dates

    print(f'[INFO] {len(dates)} date(s) to export')
    all_desc = []
    for d in dates:
        print(f'[INFO] Queuing {d}')
        all_desc.extend(export_date(d, args.bucket))
    print(f'[INFO] {len(all_desc)} tasks submitted')
    if args.poll: poll(all_desc)
    else: print('[INFO] Monitor via GEE Tasks panel or re-run with --poll.')
