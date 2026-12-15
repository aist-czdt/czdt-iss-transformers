import argparse
import logging
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import PurePath
from typing import List, Tuple

import boto3
import numpy as np
import pandas as pd
import rioxarray
import xarray as xr
import yamale
import yaml

from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_reproject as reproject
from rioxarray.merge import merge_datasets
from yamale.validators import Validator, DefaultValidators
from zarr.codecs import BloscCodec as Blosc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCHEMA_PATH = os.path.join(SCRIPT_DIR, 'schema', 'geotiff_schema.yaml')
sys.path.append(os.path.dirname(SCRIPT_DIR))

try:
    from czdt_iss_transformers.util import stage_s3
except ImportError:
    print('could not import czdt_iss_transformers.util, trying different path', file=sys.stderr)
    from .util import stage_s3

DT_UNITS = ['year', 'month', 'day', 'hour', 'minute', 'second', 'microsecond']
UNIT_STARTS = dict(year=0, month=1, day=1, hour=0, minute=0, second=0, microsecond=0)

# Configure logging: INFO for basic config, DEBUG for this module  
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(module)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

staging_dirs = []


class PythonRegexValidator(Validator):
    tag = "py_re"

    def _is_valid(self, value):
        try:
            re.compile(value)
            return True
        except:
            return False


class GeoTiffBandMapValidator(Validator):
    tag = "geotiff_band_map"

    def _is_valid(self, value):
        # Value must be dict
        if not isinstance(value, dict):
            return False

        # Must contain at least one mapping
        if len(value) == 0:
            return False

        keys = list(value.keys())
        values = list(value.values())

        # Value must be dict of int -> str
        if any([not isinstance(k, int) for k in keys]):
            return False
        if any([not isinstance(v, str) for v in values]):
            return False

        # Dict keys must be integers starting at 1 and incrementing by one
        if set(keys) != set(range(1, len(keys)+1)):
            return False

        # Values must all be unique
        if len(set(values)) != len(values):
            return False

        return True

    def fail(self, value):
        return (f'{self.get_name()} must be a flat dict mapping incrementing integers starting at one to a set of '
                f'unique strings')


VALIDATORS = DefaultValidators.copy()
VALIDATORS[PythonRegexValidator.tag] = PythonRegexValidator
VALIDATORS[GeoTiffBandMapValidator.tag] = GeoTiffBandMapValidator


def _open_tiff(path, config):
    tiff_ds = rioxarray.open_rasterio(path).to_dataset('band').rename(config['band_map'])

    # print(f'debug (open1): {tiff_ds=}')

    # Coerce the data arrays to dask to handle very large datasets
    chunk_config = config.get('chunks', {
        'time': 24,
        'latitude': 90,
        'longitude': 90,
    })

    for var in tiff_ds.data_vars:
        tiff_ds[var] = tiff_ds[var].chunk(x=chunk_config['longitude'], y=chunk_config['latitude'])

    # print(f'debug (open2): {tiff_ds=}')

    return tiff_ds


def _get_bbox_from_config(config) -> Tuple[float, float, float, float]:
    if 'bbox' in config:
        return (
            config['bbox']['min_lon'],
            config['bbox']['min_lat'],
            config['bbox']['max_lon'],
            config['bbox']['max_lat'],
        )
    else:
        return -180.0, -90.0, 180.0, 90.0


def _find_input_tiffs(input_path, pattern, aws_profile=None) -> List[str]:
    """Resolve the input to a list of local GeoTIFF paths.

    An S3 URL prefix is staged to a local temp directory and searched with the pattern, a local directory is
    searched with the pattern, and a single local file is used as is (same convention as cf2zarr).
    """
    if input_path.startswith('s3://'):
        session = boto3.Session(profile_name=aws_profile or os.getenv('AWS_PROFILE', None))
        client = session.client('s3')
        search_dir = stage_s3(input_path, client)
        staging_dirs.append(search_dir)
    elif os.path.isfile(input_path):
        return [input_path]
    elif os.path.isdir(input_path):
        search_dir = input_path
    else:
        raise ValueError(f'Input path does not exist: {input_path}')

    input_tiffs = []

    for root, dirs, files in os.walk(search_dir):
        for filename in files:
            path = os.path.join(root, filename)
            if PurePath(path).match(pattern):
                input_tiffs.append(path)

    return input_tiffs


def convert_cog_to_zarr(
    config_path,
    input_path,
    output_path,
    pattern='*.tif',
    duration=None,
    aws_profile=None,
):
    """Convert GeoTIFF (COG) files to a Zarr store on a regular EPSG:4326 grid.

    Args:
        config_path: Path to configuration YAML file (see schema/geotiff_schema.yaml)
        input_path: Input GeoTIFFs: S3 URL prefix, local directory, or a single local file
        output_path: Output zarr filename/path
        pattern: Glob pattern to match files in a directory or S3 prefix (default: '*.tif')
        duration: Maximum time duration as pandas.Timedelta (default: None)
        aws_profile: AWS profile name (default: None)

    Returns:
        xarray.Dataset: The processed dataset
    """
    schema = yamale.make_schema(SCHEMA_PATH, validators=VALIDATORS)
    data = yamale.make_data(config_path)

    yamale.validate(schema, data, strict=True)

    with open(config_path, 'r') as fp:
        config = yaml.safe_load(fp)

    times = {}
    filename_pattern = re.compile(config['filename_pattern'])

    input_tiffs = _find_input_tiffs(input_path, pattern, aws_profile)

    if len(input_tiffs) == 0:
        raise ValueError(f'no tiffs found for input {input_path} with pattern {pattern}')

    chunk_config = config.get('chunks', {
        'time': 24,
        'latitude': 90,
        'longitude': 90,
    })

    for tiff in input_tiffs:
        match = filename_pattern.match(os.path.basename(tiff))
        if match is None:
            raise ValueError(f'Input tiff {os.path.basename(tiff)} does not match pattern {config["filename_pattern"]}')

        ts_string = match.groupdict()[config['timestamp']['group']]
        ts = datetime.strptime(ts_string, config['timestamp']['dt_string'])

        if 'round_down_to' in config['timestamp']:
            ts = ts.replace(
                **{u: UNIT_STARTS[u] for u in DT_UNITS[DT_UNITS.index(config['timestamp']['round_down_to'])+1:]}
            )

        logger.debug(f'Mapped input {tiff} to time {ts}')
        times.setdefault(ts, []).append(tiff)

    logger.info(f'Mapped inputs to {len(times)} times')

    reprojected_slices = []
    resampling_method = config.get('resampling_method', 'nearest')

    gbox = GeoBox.from_bbox(
        _get_bbox_from_config(config),
        "epsg:4326",
        resolution=config['resolution_deg'],
    )

    logger.debug(f'Target bbox for mapping: {gbox}')

    for timestamp in sorted(times.keys()):
        logger.debug(f'Opening and merging {len(times[timestamp])} tiffs for timestamp {timestamp}')

        tiffs = [_open_tiff(f, config) for f in times[timestamp]]

        if len(tiffs) > 1:
            times[timestamp] = merge_datasets(tiffs)
        else:
            times[timestamp] = tiffs[0]

        # print(f'debug (postMerge): {times[timestamp]}')

        if times[timestamp].rio.crs.to_epsg() != 4326:
            if config['resolution_deg'] <= 0:
                raise ValueError('resolution_deg must be greater than zero')

            logger.debug('Reprojecting to EPSG:4326')
            reprojected = reproject(
                src=times[timestamp],
                how=gbox,
                resampling=resampling_method,
                src_nodata=config.get('nodata', 'auto'),
                dst_nodata=config.get('nodata', 'auto'),
            )

            for var in reprojected.data_vars:
                logger.debug(f'{var} dtypes - reprojected: {reprojected[var].dtype}, original: {times[timestamp][var].dtype}')
                if reprojected[var].dtype != times[timestamp][var].dtype:
                    logger.debug(f'Casting {var} from {reprojected[var].dtype} back to {times[timestamp][var].dtype}')
                    reprojected[var] = reprojected[var].astype(times[timestamp][var].dtype)
        else:
            logger.debug('Data in required projection. Using native data')
            reprojected = times[timestamp].rename(x='longitude', y='latitude')

        # print(f'debug (post reproj): {reprojected}')
        # print(f'debug (post reproj): {reprojected[list(reprojected.data_vars)[0]]}')

        # if 'nodata' in config:
        #     for var in reprojected.data_vars:
        #         # print(f'Masking nodata values of {config["nodata"]} in {var}')
        #         # reprojected[var] = reprojected[var].where(reprojected[var] != config['nodata'])
        #         reprojected[var].attrs['_FillValue'] = config['nodata']

        logger.debug('Adding timestamp')
        reprojected = reprojected.expand_dims('time').assign_coords(
            time=[np.datetime64(timestamp, 'ns')]
        )

        logger.debug(f'Finished dataset for timestamp:\n{reprojected}')
        reprojected_slices.append(reprojected)

    final_ds = xr.concat(reprojected_slices, dim='time').sortby('time')
    logger.info(f'Concatenated all timestamps into single dataset:\n{final_ds}')

    if duration is not None:
        ds_duration = pd.Timedelta((final_ds['time'][-1] - final_ds['time'][0]).data.item())

        logger.info(f'New dataset duration: {ds_duration}')

        if ds_duration > duration:
            logger.warning('Dataset duration exceeds max duration provided')

            idx = 0

            while pd.Timedelta((final_ds['time'][-1] - final_ds['time'][idx]).data.item()) > duration:
                idx += 1

            final_ds = final_ds.isel(time=slice(idx, None))

            logger.info(f'Dropped {idx:,} time steps. New dataset duration: '
                  f'{pd.Timedelta((final_ds["time"][-1] - final_ds["time"][0]).data.item())}')

    logger.debug(f'Setting chunk config: {chunk_config}')

    for var in final_ds.data_vars:
        final_ds[var] = final_ds[var].chunk(chunk_config)

    compressor = Blosc(cname="blosclz", clevel=9)
    encoding = {vname: {'compressors': [compressor]} for vname in final_ds.data_vars}

    if 'nodata' in config:
        for var in final_ds.data_vars:
            encoding[var]['fill_value'] = config['nodata']

    logger.info(f'Writing to zarr file: {output_path}')

    final_ds.to_zarr(
        output_path,
        mode='w-',
        encoding=encoding,
        consolidated=True,
        write_empty_chunks=False
    )

    return final_ds


def main(args):
    """Main function for CLI usage"""
    return convert_cog_to_zarr(
        config_path=args.config,
        input_path=args.input_s3,
        output_path=os.path.join('output', args.output),
        pattern=args.pattern,
        duration=args.duration,
    )


def cli_main():
    """Entry point for CLI script"""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '-i', '--input', '--input-s3',
        dest='input_s3',
        required=True,
        help='Input GeoTIFFs: S3 URL prefix to stage, local directory, or a single local file'
    )

    parser.add_argument(
        '-c', '--config',
        required=True,
        help='YAML config file for input dataset'
    )

    parser.add_argument(
        '-p', '--pattern',
        default='*.tif',
        help='Glob pattern to match'
    )

    parser.add_argument(
        '-d', '--duration',
        type=pd.Timedelta,
        default=None,
        help='If set, this is the maximum difference in max-min time of the output dataset. Defined as an ISO 8601 '
             'Duration (or anything else parseable by pandas.Timedelta)'
    )

    parser.add_argument(
        '-o', '--output',
        required=True,
        help='Output zarr filename'
    )

    args = parser.parse_args()

    logger.debug(f'CLI arguments: {args}')

    try:
        main(args)
    finally:
        for sd in staging_dirs:
            try:
                logger.debug(f'Cleaning up staging dir: {sd}')
                shutil.rmtree(sd)
            except Exception as e:
                logger.error(f'Failed to remove staging dir: {sd}: {e}')


if __name__ == '__main__':
    cli_main()
