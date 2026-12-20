"""
Upload LFMC GeoTIFFs to an existing GEE ImageCollection.

Per image:
  1. Upload the TIF to gs://<bucket>/lfmc/<basename>
  2. Submit an ingestion task to GEE: asset id ends with the date,
     system:time_start derived from the YYYY-MM-DD in the filename.

Usage:
  SHERLOCK=1 python upload_lfmc_to_gee.py [--collection <asset_id>]
"""

import argparse
import glob
import os
import re
import sys
import time

import ee
import pandas as pd
from google.oauth2 import service_account
from google.cloud import storage


def sm_window(target):
    """SM bin window (start, end_exclusive) as ISO-UTC strings, from target end date.
    15th -> 1st..16th; end-of-month -> 16th..1st of next month."""
    d = pd.Timestamp(target)
    if d.day == 15:
        start, end = d.replace(day=1), d.replace(day=16)
    else:
        start, end = d.replace(day=16), (d + pd.Timedelta(days=1))
    return start.strftime('%Y-%m-%dT00:00:00Z'), end.strftime('%Y-%m-%dT00:00:00Z')

sys.path.insert(0, os.path.dirname(__file__))
from dirs import dir_data

KEY_FILE = '/oak/stanford/groups/konings/projects/rao_2020/code/env/gcp_service_account.json'
SERVICE_ACCOUNT = 'lfmc-103@project-3af726f4-b7ec-4b39-ae4.iam.gserviceaccount.com'
PROJECT = 'project-3af726f4-b7ec-4b39-ae4'

DEFAULT_COLLECTION = 'projects/earthengine-legacy/assets/users/kkraoj/lfm-mapper/lfmc_col_25_may_2021'
DEFAULT_BUCKET = 'lfmc-inputs'
LFMC_DIR = os.path.join(dir_data, 'lfmc_maps')

# Accepts both lfmc_map_YYYY-MM-DD.tif (old pipeline) and
# lfmc_map_YYYY-MM-DD_phase17.tif (new pipeline).
DATE_RE = re.compile(r'lfmc_map_(\d{4}-\d{2}-\d{2})(?:_phase17)?\.tif$')


def get_clients():
    ee.Initialize(credentials=ee.ServiceAccountCredentials(SERVICE_ACCOUNT, KEY_FILE))
    gcs_creds = service_account.Credentials.from_service_account_file(KEY_FILE)
    storage_client = storage.Client(project=PROJECT, credentials=gcs_creds)
    return storage_client


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--collection', default=DEFAULT_COLLECTION)
    parser.add_argument('--bucket', default=DEFAULT_BUCKET)
    parser.add_argument('--gcs-prefix', default='lfmc')
    parser.add_argument('--date', default=None, help='Only upload this date (YYYY-MM-DD)')
    parser.add_argument('--phase17-only', action='store_true',
                        help='Only upload phase17 maps (lfmc_map_*_phase17.tif)')
    parser.add_argument('--force', action='store_true',
                        help='Re-ingest even if asset already exists (overwrite)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    storage_client = get_clients()
    bucket = storage_client.bucket(args.bucket)

    if args.date:
        # Prefer phase17 variant if it exists
        p17 = os.path.join(LFMC_DIR, f'lfmc_map_{args.date}_phase17.tif')
        old = os.path.join(LFMC_DIR, f'lfmc_map_{args.date}.tif')
        tifs = [p17] if os.path.exists(p17) else ([old] if os.path.exists(old) else [])
    elif args.phase17_only:
        tifs = sorted(glob.glob(os.path.join(LFMC_DIR, 'lfmc_map_*_phase17.tif')))
    else:
        tifs = sorted(glob.glob(os.path.join(LFMC_DIR, 'lfmc_map_*.tif')))
    print(f'[INFO] Found {len(tifs)} LFMC TIFs in {LFMC_DIR}')

    pairs = []
    for f in tifs:
        m = DATE_RE.search(os.path.basename(f))
        if not m:
            print(f'  skip (no date in name): {os.path.basename(f)}')
            continue
        pairs.append((m.group(1), f))

    # Skip dates already in the collection (unless --force)
    if not args.force:
        try:
            existing = {a['name'].split('/')[-1]
                        for a in ee.data.listAssets({'parent': args.collection}).get('assets', [])}
        except Exception:
            existing = set()
        before = len(pairs)
        pairs = [(d, p) for d, p in pairs if f'lfmc_map_{d}' not in existing]
        skipped_existing = before - len(pairs)
        if skipped_existing:
            print(f'[INFO] Skipping {skipped_existing} dates already in collection')
    else:
        print(f'[INFO] --force: will re-ingest all matched files (overwrite)')

    print(f'[INFO] {len(pairs)} files to process')
    print(f'[INFO] Target collection: {args.collection}')
    print(f'[INFO] GCS staging: gs://{args.bucket}/{args.gcs_prefix}/')

    if args.dry_run:
        for date, path in pairs:
            print(f'  would upload {date}: {path}')
        return

    task_ids = []
    for date, path in pairs:
        basename = os.path.basename(path)
        gcs_obj = f'{args.gcs_prefix}/{basename}'
        gcs_uri = f'gs://{args.bucket}/{gcs_obj}'
        size_mb = os.path.getsize(path) / 1e6

        # 1. Upload to GCS (skip if same size already there)
        blob = bucket.blob(gcs_obj)
        if blob.exists() and blob.reload() is None and blob.size == os.path.getsize(path):
            print(f'  [{date}] already in GCS ({size_mb:.1f} MB), skipping upload')
        else:
            print(f'  [{date}] uploading {size_mb:.1f} MB -> {gcs_uri} ...')
            blob.upload_from_filename(path)

        # 2. Submit ingestion task
        asset_id = f'{args.collection}/lfmc_map_{date}'
        task_id = ee.data.newTaskId(1)[0]
        start_iso, end_iso = sm_window(date)
        request = {
            'name': asset_id,
            'tilesets': [{'sources': [{'uris': [gcs_uri]}]}],
            'startTime': start_iso,
            'endTime': end_iso,
            'properties': {'date': date},
            'pyramidingPolicy': 'MEAN',
        }
        try:
            ee.data.startIngestion(task_id, request, allow_overwrite=True)
            task_ids.append((task_id, date))
            print(f'  [{date}] ingestion task {task_id} submitted -> {asset_id}')
        except Exception as e:
            print(f'  [{date}] INGESTION FAILED: {e}')

    print(f'\n[INFO] {len(task_ids)} ingestion tasks submitted. Poll with `earthengine task list` or in the GEE Code Editor Tasks panel.')


if __name__ == '__main__':
    main()
