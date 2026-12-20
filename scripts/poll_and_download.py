"""Poll GEE tasks every 60s. Download completed c02-match + era5 TIFs."""
import os, time, re
from google.cloud import storage
import ee

os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = '/oak/stanford/groups/konings/projects/rao_2020/code/env/gcp_service_account.json'
ee.Initialize(credentials=ee.ServiceAccountCredentials(
    'lfmc-103@project-3af726f4-b7ec-4b39-ae4.iam.gserviceaccount.com',
    '/oak/stanford/groups/konings/projects/rao_2020/code/env/gcp_service_account.json'))

DEST_ROOT = '/oak/stanford/groups/konings/projects/rao_2020/data'
PREFIX_MAP = {
    'inputs_250m_c02_match/': f'{DEST_ROOT}/inputs_250m_c02_match',
    'era5_rolling/':          f'{DEST_ROOT}/era5_rolling',
    'era5_climatology/':      f'{DEST_ROOT}/era5_climatology',
}
for d in PREFIX_MAP.values(): os.makedirs(d, exist_ok=True)

client = storage.Client()
bucket = client.bucket('lfmc-inputs')
downloaded = set()

def download_new(prefix, dest):
    for blob in client.list_blobs('lfmc-inputs', prefix=prefix):
        name = blob.name
        if name in downloaded: continue
        local = os.path.join(dest, os.path.basename(name))
        if os.path.exists(local) and os.path.getsize(local) == blob.size:
            downloaded.add(name); continue
        try:
            blob.download_to_filename(local)
            downloaded.add(name)
            print(f'  ↓ {name} ({blob.size/1e6:.1f} MB)', flush=True)
        except Exception as e:
            print(f'  FAILED {name}: {e}', flush=True)

while True:
    tasks = ee.data.getTaskList()
    from collections import Counter
    cnt = Counter()
    for t in tasks[:400]:
        d = t.get('description', '')
        if 'c02match' in d or 'era5' in d:
            cnt[t['state']] += 1
    print(f'[{time.strftime("%H:%M:%S")}] tasks: {dict(cnt)}  downloaded so far: {len(downloaded)}', flush=True)
    for prefix, dest in PREFIX_MAP.items():
        download_new(prefix, dest)
    if cnt.get('READY', 0) == 0 and cnt.get('RUNNING', 0) == 0:
        print('[DONE] no READY/RUNNING tasks left')
        break
    time.sleep(90)
