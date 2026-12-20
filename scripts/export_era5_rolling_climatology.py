"""Export ERA5-Land rolling climate + climatology rasters matching the per-site
cache logic in build_climate_daily() and build_climatology().

Each rolling export = one multi-band raster per target date (10 bands matching
DYNAMIC_CLIMATE order: p30, p90, p180, vpd15, vpd30, t2m15, swvl1_15, swvl1_30,
swvl_rz_15, swvl_rz_30).

Climatology export = one multi-band raster (10 bands matching STATIC_CLIMATOLOGY
order: clim_prcp_annual, clim_prcp_summer, clim_prcp_cov, clim_vpd_mean,
clim_vpd_max, clim_vpd_summer, clim_swvl1_mean, clim_swvl_rz_mean,
clim_swvl_rz_summer, clim_t2m_mean) computed from 2015-01-01 to 2023-12-31.

Uses native ERA5-Land resolution (~11 km). Output in GCS bucket lfmc-inputs.
"""
import ee, argparse, pandas as pd, time
from pandas.tseries.offsets import DateOffset

KEY = '/oak/stanford/groups/konings/projects/rao_2020/code/env/gcp_service_account.json'
SVC = 'lfmc-103@project-3af726f4-b7ec-4b39-ae4.iam.gserviceaccount.com'
ee.Initialize(credentials=ee.ServiceAccountCredentials(SVC, KEY))

ROI = ee.FeatureCollection('users/kkraoj/west_usa').geometry().bounds()
COLL = 'ECMWF/ERA5_LAND/DAILY_AGGR'

# ---- Helpers ----
def kpa_vpd_from_t_dew(t2m, dew):
    """Compute VPD (kPa) from T2m (K) and dewpoint (K) using Magnus formula.
    Returns ee.Image in kPa."""
    T = t2m.subtract(273.15)  # C
    Td = dew.subtract(273.15)
    def sat(x):
        return x.multiply(17.625).divide(x.add(243.04)).exp().multiply(0.6108)  # kPa
    return sat(T).subtract(sat(Td)).max(0)

def era5_daily_image(start, end):
    """ImageCollection of per-day T2m, dew, precip, swvl1, swvl2, swvl3,
    swvl_rz (thickness-weighted 7-100cm) and VPD, over [start, end)."""
    coll = ee.ImageCollection(COLL).filterDate(start, end)
    def enrich(img):
        t2m = img.select('temperature_2m')
        dew = img.select('dewpoint_temperature_2m')
        prcp = img.select('total_precipitation_sum').multiply(1000)  # m -> mm/day
        s1 = img.select('volumetric_soil_water_layer_1')
        s2 = img.select('volumetric_soil_water_layer_2')
        s3 = img.select('volumetric_soil_water_layer_3')
        # Thickness-weighted root zone (layer 2 = 7-28 cm = 21cm thick,
        # layer 3 = 28-100 cm = 72cm thick). Total 93cm (7-100cm).
        rz = s2.multiply(21).add(s3.multiply(72)).divide(93)
        vpd = kpa_vpd_from_t_dew(t2m, dew)
        return (img.addBands(vpd.rename('vpd'))
                   .addBands(rz.rename('swvl_rz'))
                   .addBands(prcp.rename('prcp'))
                   .select(['temperature_2m', 'prcp', 'vpd',
                            'volumetric_soil_water_layer_1', 'swvl_rz'])
                   .rename(['t2m', 'prcp', 'vpd', 'swvl1', 'swvl_rz']))
    return coll.map(enrich)


# ---- Rolling export ----
def export_rolling(target_date, bucket, tag):
    """One multi-band image: 10 rolling features at date=target_date."""
    end = pd.Timestamp(target_date) + pd.Timedelta(days=1)
    starts = {'180d': end - pd.Timedelta(days=180),
              '90d':  end - pd.Timedelta(days=90),
              '30d':  end - pd.Timedelta(days=30),
              '15d':  end - pd.Timedelta(days=15)}
    end_str = end.strftime('%Y-%m-%d')
    coll_180 = era5_daily_image(starts['180d'].strftime('%Y-%m-%d'), end_str)
    coll_90  = era5_daily_image(starts['90d'].strftime('%Y-%m-%d'),  end_str)
    coll_30  = era5_daily_image(starts['30d'].strftime('%Y-%m-%d'),  end_str)
    coll_15  = era5_daily_image(starts['15d'].strftime('%Y-%m-%d'),  end_str)

    p30  = coll_30.select('prcp').sum().rename('p30')
    p90  = coll_90.select('prcp').sum().rename('p90')
    p180 = coll_180.select('prcp').sum().rename('p180')
    vpd15 = coll_15.select('vpd').mean().rename('vpd15')
    vpd30 = coll_30.select('vpd').mean().rename('vpd30')
    t2m15 = coll_15.select('t2m').mean().subtract(273.15).rename('t2m15')
    sw1_15 = coll_15.select('swvl1').mean().rename('swvl1_15')
    sw1_30 = coll_30.select('swvl1').mean().rename('swvl1_30')
    swr_15 = coll_15.select('swvl_rz').mean().rename('swvl_rz_15')
    swr_30 = coll_30.select('swvl_rz').mean().rename('swvl_rz_30')
    out = (p30.addBands(p90).addBands(p180).addBands(vpd15).addBands(vpd30)
             .addBands(t2m15).addBands(sw1_15).addBands(sw1_30)
             .addBands(swr_15).addBands(swr_30))
    desc = f'era5_rolling_{tag}_{target_date}'
    task = ee.batch.Export.image.toCloudStorage(
        image=out, description=desc, bucket=bucket,
        fileNamePrefix=f'era5_rolling/{target_date}',
        scale=11000, region=ROI, maxPixels=1e11, fileFormat='GeoTIFF')
    task.start()
    return desc


# ---- Climatology export ----
def export_climatology(bucket, start='2015-01-01', end='2024-01-01'):
    coll = era5_daily_image(start, end)
    # Build per-month aggregates for seasonality
    def monthly_prcp_sum(m):
        return (coll.filter(ee.Filter.calendarRange(m, m, 'month'))
                .select('prcp').sum()
                .set('month', m))
    monthly = ee.ImageCollection([monthly_prcp_sum(m) for m in range(1, 13)])
    years = pd.Timestamp(end) - pd.Timestamp(start)
    years = years.days / 365.25

    # Features
    prcp_annual = coll.select('prcp').sum().divide(years).rename('clim_prcp_annual')
    prcp_summer = (coll.filter(ee.Filter.calendarRange(6, 8, 'month'))
                   .select('prcp').sum().divide(years).rename('clim_prcp_summer'))
    # Monthly mean + CoV
    monthly_mean = monthly.mean()
    monthly_stddev = monthly.reduce(ee.Reducer.stdDev())
    prcp_cov = monthly_stddev.divide(monthly_mean.max(1e-6)).rename('clim_prcp_cov')

    vpd_mean = coll.select('vpd').mean().rename('clim_vpd_mean')
    vpd_max = coll.select('vpd').reduce(ee.Reducer.percentile([99])).rename('clim_vpd_max')
    vpd_summer = (coll.filter(ee.Filter.calendarRange(6, 8, 'month'))
                  .select('vpd').mean().rename('clim_vpd_summer'))
    swvl1_mean = coll.select('swvl1').mean().rename('clim_swvl1_mean')
    swvl_rz_mean = coll.select('swvl_rz').mean().rename('clim_swvl_rz_mean')
    swvl_rz_summer = (coll.filter(ee.Filter.calendarRange(6, 8, 'month'))
                      .select('swvl_rz').mean().rename('clim_swvl_rz_summer'))
    t2m_mean = coll.select('t2m').mean().subtract(273.15).rename('clim_t2m_mean')

    out = (prcp_annual.addBands(prcp_summer).addBands(prcp_cov)
                      .addBands(vpd_mean).addBands(vpd_max).addBands(vpd_summer)
                      .addBands(swvl1_mean).addBands(swvl_rz_mean).addBands(swvl_rz_summer)
                      .addBands(t2m_mean))
    desc = 'era5_climatology_2015_2023'
    task = ee.batch.Export.image.toCloudStorage(
        image=out, description=desc, bucket=bucket,
        fileNamePrefix='era5_climatology/clim_2015_2023',
        scale=11000, region=ROI, maxPixels=1e11, fileFormat='GeoTIFF')
    task.start()
    return desc


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', nargs='+', help='Rolling export target dates (YYYY-MM-DD, SM bin END)')
    ap.add_argument('--climatology', action='store_true', help='Also export climatology once')
    ap.add_argument('--tag', default='sm', help='Tag for rolling exports')
    ap.add_argument('--bucket', default='lfmc-inputs')
    args = ap.parse_args()
    descs = []
    if args.climatology:
        print('Submitting climatology export...')
        descs.append(export_climatology(args.bucket))
    for d in args.dates or []:
        print(f'Submitting rolling export for {d}')
        descs.append(export_rolling(d, args.bucket, args.tag))
    print(f'[INFO] {len(descs)} tasks submitted. Monitor via GEE Tasks or re-run with --poll.')
