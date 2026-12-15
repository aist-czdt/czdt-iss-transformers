import argparse
import logging
import os
import shutil
import sys
from datetime import datetime, timezone
from urllib.parse import urlparse
from pathlib import Path
from typing import Tuple
from rio_stac import create_stac_item

import boto3
import numpy as np
import rasterio
import rasterio.shutil
import xarray as xr
import pystac
from xarray import DataArray

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

try:
    from czdt_iss_transformers.util import open_zarr
except ImportError:
    print('could not import czdt_iss_transformers.util, trying different path', file=sys.stderr)
    from .util import open_zarr

# Configure logging: INFO for basic config, DEBUG for this module  
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(module)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

staging_dirs = []

# TODO: Permit user to define these
DRIVER_KWARGS = {}
DRIVER_OPTIONS = [
    'blocksize', 'compress', 'level', 'max_z_error', 'max_z_error_overview', 'quality', 'jxl_lossless',
    'jxl_effort', 'jxl_distance', 'jxl_alpha_distance', 'num_threads', 'nbits', 'predictor', 'bigtiff',
    'resampling', 'overview_resampling', 'warp_resampling', 'overviews', 'overview_count', 'overview_compress',
    'overview_quality', 'overview_predictor', 'geotiff_version', 'sparse_ok', 'statistics', 'tiling_scheme',
    'zoom_level', 'zoom_level_strategy', 'target_srs', 'res', 'extent', 'aligned_levels', 'add_alpha'
]
COLLECTION_GLOBAL_PROPERTIES = ['title', 'instrument', 'platform', 'Conventions', 'summary', 'processing_level']
# Collection-title overrides keyed by collection-id prefix. The collection id is "<concept_id>-<var_name>"; when it
# starts with one of these prefixes the collection title becomes the replacement followed by the rest of the id, instead
# of the source file's "title" global attribute. The CBEFS pipeline names its collections
# "chesroms_ECB_HR_avg-<layer>-<run>-<var>" and the catalog presents them as "VIMS CBEFS : ECB_HR_avg-<layer>-<run>-<var>".
COLLECTION_TITLE_PREFIX_OVERRIDES = {
    'chesroms_': 'VIMS CBEFS : ',
}


def collection_title_override(collection_id):
    """Return the overridden title for collection_id, or None when no COLLECTION_TITLE_PREFIX_OVERRIDES prefix matches."""
    for prefix, replacement in COLLECTION_TITLE_PREFIX_OVERRIDES.items():
        if collection_id.startswith(prefix):
            return replacement + collection_id[len(prefix):]
    return None


def open_zarr_dataset(zarr_url, zarr_access):
    parsed_url = urlparse(zarr_url)

    if parsed_url.scheme in ('', 'file'):
        logger.info(f'Opening local zarr dataset at {zarr_url}')
        ds = xr.open_zarr(zarr_url, consolidated=True)
        logger.debug(f'Dataset info: {ds}')
        return ds

    session = boto3.Session(profile_name=os.getenv('AWS_PROFILE', None))
    client = session.client('s3')
    credentials = session.get_credentials().get_frozen_credentials()

    ds, stage_dir = open_zarr(zarr_url, zarr_access, client, credentials)

    if stage_dir is not None:
        staging_dirs.append(stage_dir)

    logger.info(f'Opened zarr dataset at {zarr_url}')
    logger.debug(f'Dataset info: {ds}')
    return ds


def extract_bounds(data):
    """Extract spatial bounds from xarray DataArray.
    
    Args:
        data (xr.DataArray): Rasterized data with x/y coordinates
        
    Returns:
        tuple: (minx, miny, maxx, maxy) in EPSG:4326
    """
    x_coords = data.coords['x'].values
    y_coords = data.coords['y'].values
    
    minx, maxx = float(x_coords.min()), float(x_coords.max())
    miny, maxy = float(y_coords.min()), float(y_coords.max())
    
    return (minx, miny, maxx, maxy)


def s3_to_https(s3_url):
    """
    Convert an S3 URL to an HTTPS URL.
    
    Example:
        s3://my-bucket/path/to/file.txt ->
        https://my-bucket.s3.amazonaws.com/path/to/file.txt
    """
    if not s3_url.startswith("s3://"):
        raise ValueError("Invalid S3 URL. It must start with 's3://'")

    # Remove the 's3://' prefix
    without_prefix = s3_url[5:]

    # Split into bucket and key
    parts = without_prefix.split('/', 1)
    if len(parts) != 2:
        raise ValueError("Invalid S3 URL format. Must be 's3://bucket/key'")

    bucket, key = parts
    https_url = f"https://{bucket}.s3.amazonaws.com/{key}"
    return https_url


def create_stac_item_loc(cog_path, datetime_obj, var_attrs, global_attrs, collection_id, zarr_url, source=None):
    """Create STAC Item from COG file metadata.
    
    Args:
        cog_path (str): Path to COG file
        datetime_obj (datetime): Timestamp for the data
        var_attrs (dict): Variable attributes from Zarr
        global_attrs (dict): Global attributes from Zarr dataset
        collection_id (str): Collection ID to reference
        zarr_url (str): Path to the ZARR folder
        source (str): Source granule ID for this COG
        
    Returns:
        pystac.Item: STAC item object
    """
    
    # Generate item ID from filename
    item_id = Path(cog_path).stem

    props = {
        'ProductionDateTime': datetime.now(timezone.utc).replace(tzinfo=None).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }

    if source:
        props['SourceGranule'] = source
    
    # Create STAC item
    item = create_stac_item(
        cog_path,
        id=item_id,
        input_datetime=datetime_obj,
        properties=props,
        asset_href="",
        with_proj=True,
        with_raster=True,
        with_eo=True
    )
    
    # Add variable-specific properties
    for key, value in var_attrs.items():
        if isinstance(value, (str, int, float, bool)):
            item.properties[f"var:{key}"] = value
    
    # Add selected global properties
    global_props = ['Title', 'Institution', 'Source', 'Conventions']
    for prop in global_props:
        if prop in global_attrs:
            item.properties[f"global:{prop}"] = global_attrs[prop]

    # Assume the STAC item JSON will be stored here (doesn't need to exist)
    item_json_path = Path("output") / collection_id / item_id / f"{item_id}.json"
    item_json_dir = item_json_path.parent

    # Create relative path from STAC item location to COG file
    # COG files are in root output directory, so we need to go up 3 levels
    # Compute relative hrefs for assets
    cog_href = os.path.relpath(cog_path, start=item_json_dir)

    # Handle Zarr
    parsed_zarr = urlparse(zarr_url)
    if parsed_zarr.scheme == "s3":
        # Convert S3 URL to HTTPS
        bucket, key = parsed_zarr.netloc, parsed_zarr.path.lstrip("/")
        zarr_href = f"https://{bucket}.s3.amazonaws.com/{key}"
    else:
        zarr_href = os.path.relpath(zarr_url, start=item_json_dir)

    # Update COG asset href
    if "asset" in item.assets:
        item.assets["asset"].href = cog_href

    # Add Zarr asset
    item.add_asset(
        key="zarr",
        asset=pystac.Asset(
            href=zarr_href,
            roles=["data"]
        )
    )
    
    # Link to collection
    item.collection_id = collection_id
    
    return item


def create_stac_collection_from_items(items, global_attrs, concept_id, var_name):
    """Create STAC Collection from actual items with computed extents.
    
    Args:
        items (list): List of STAC items for this collection
        global_attrs (dict): Global attributes from Zarr dataset
        concept_id (str): The DAAC concept id
        var_name: the collection variable name
        
    Returns:
        pystac.Collection: STAC collection with proper extents
    """
    # Get collection info from first item
    first_item = items[0]
    collection_id = first_item.collection_id
    # Create collection
    collection = pystac.Collection(
        id=collection_id,
        description=f"{concept_id} {var_name} data collection",
        extent=None
    )
    
    collection.add_items(items)
    collection.update_extent_from_items()
    
    # Add global properties at collection level
    for attr in COLLECTION_GLOBAL_PROPERTIES:
        if attr in global_attrs:
            collection.extra_fields[attr] = global_attrs[attr]

    title_override = collection_title_override(collection_id)
    if title_override is not None:
        collection.extra_fields['title'] = title_override
    
    # Add metadata derived from collection_id
    collection.extra_fields["variable_name"] = var_name
    collection.extra_fields["concept_id"] = concept_id
    
    return collection


def create_stac_catalog(concept_id, all_collections, global_attrs):
    """Create STAC catalog with collections and items.
    
    Args:
        concept_id (str): Base concept identifier
        all_collections (list): All STAC collections created
        global_attrs (dict): Global attributes from Zarr dataset
        output_dir (str): Output directory path
        
    Returns:
        pystac.Catalog: Root STAC catalog
    """
    # Create root catalog
    catalog = pystac.Catalog(
        id=f"{concept_id}-catalog",
        description=f"STAC catalog for {concept_id} dataset"
    )
    
    for collection in all_collections:        
        # Add collection to catalog
        catalog.add_child(collection)
    
    return catalog


def clip_valid_extent(
    data: DataArray,
    nodata_values=None
) -> DataArray:
    """Crop raster to the bounding box of valid pixels."""

    # Exclude NaN and infinity
    valid = np.isfinite(data)

    # Collect NoData values from metadata
    fill_values = [
        data.rio.nodata,
        data.rio.encoded_nodata,
        data.attrs.get("_FillValue"),
        data.attrs.get("missing_value"),
        data.attrs.get("NODATA"),
        data.attrs.get("nodata"),
        data.attrs.get("NoData"),
        data.attrs.get("nodatavals"),
        data.encoding.get("_FillValue"),
        data.encoding.get("missing_value"),
    ]

    # Include explicitly supplied NoData values
    if nodata_values is not None:
        fill_values.append(nodata_values)

    # Exclude numeric NoData values
    for values in fill_values:
        if values is not None:
            for value in np.atleast_1d(values):
                if np.isfinite(value):
                    valid = valid & (data != value)

    # Identify spatial dimensions
    x_dim = data.rio.x_dim
    y_dim = data.rio.y_dim

    # Identify rows and columns containing valid pixels
    valid_rows = np.flatnonzero(
        valid.any(dim=x_dim).values
    )
    valid_cols = np.flatnonzero(
        valid.any(dim=y_dim).values
    )

    # Handle entirely empty rasters
    if valid_rows.size == 0 or valid_cols.size == 0:
        logger.warning(
            "No valid pixels found; retaining original extent"
        )
        return data

    # Crop to bounding box
    indexers = {
        y_dim: slice(valid_rows[0], valid_rows[-1] + 1),
        x_dim: slice(valid_cols[0], valid_cols[-1] + 1)
    }

    clipped = data.isel(indexers).where(valid.isel(indexers))

    logger.info(
        f"Clipped raster from {data.shape} to {clipped.shape}"
    )

    return clipped


def convert_timeslice_to_cog(input_data: DataArray, time, var_name, lat_c, lon_c, 
                             output_filename_prefix,
                             output_dir="output") -> Tuple[DataArray, str]:
    data = input_data.sel(time=time)
    data = data.rio.write_crs("epsg:4326")
    data = data.rename({lon_c: 'x', lat_c: 'y'})
    dt = time.values.astype('datetime64[s]').item()
    data.attrs = {k.upper(): v for k, v in data.attrs.items()}

    try:
        latitude = data['y'].to_numpy()

        if latitude[1] - latitude[0] >= 0:
            logger.debug(f'Flipping latitude for {var_name}')
            data = data.isel({'y': slice(None, None, -1)})
    except Exception as e:
        logger.warning(f'Could not check latitude ordering for {var_name} due to {e}')

    filename = f'{output_filename_prefix}_{dt.strftime("%Y-%m-%dT%H%M%SZ")}_{var_name}.tif'

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)

    # Write exactly the decoded physical values as float32 with NaN nodata, and never create the file through
    # rasterio's COG driver: with rasterio 1.5.1 on GDAL 3.13.3 (conda-forge, Sept 2026) that path allocates
    # its intermediate as 8-bit, so every MUR SST COG held Kelvin modulo 256 with land as 0 while the Zarr held
    # 271..307 K. Writing a tiled GeoTIFF and converting it with GDAL's copy path is correct on both stacks.
    data = data.astype('float32')
    data.encoding = {}
    data = data.rio.write_nodata(np.nan, encoded=False)

    # Clip to the spatial extent of valid observations
    data = clip_valid_extent(data)

    logger.debug(f'Writing timestep {dt} to {out_path}')

    tmp_path = out_path + '.gtiff.tmp'
    data.rio.to_raster(tmp_path, driver='GTiff', dtype='float32', tiled=True, compress='deflate',
                       blockxsize=512, blockysize=512, sharing=False)
    rasterio.shutil.copy(tmp_path, out_path, driver='COG', compress='deflate', overviews='AUTO',
                         overview_resampling='average', **DRIVER_KWARGS)
    os.remove(tmp_path)
    _verify_cog_matches(data, out_path)
    return data, out_path


def _verify_cog_matches(data: DataArray, path: str) -> None:
    """Fail loudly if the file on disk does not hold the array's values (guards against writer regressions)."""
    src_max = float(np.nanmax(data.values)) if np.isfinite(data.values).any() else None
    with rasterio.open(path) as ds:
        band = ds.read(1)
    file_max = float(np.nanmax(band)) if np.isfinite(band).any() else None
    if src_max is not None and (file_max is None or abs(file_max - src_max) > 1e-3 * max(1.0, abs(src_max))):
        raise RuntimeError(f'COG value mismatch for {path}: array max {src_max} but file max {file_max}; '
                           f'the raster writer altered the values')


def main(args):
    zarr_url = args.zarr
    time_c = args.time
    lat_c = args.latitude
    lon_c = args.longitude

    ds = open_zarr_dataset(zarr_url, args.zarr_access)

    logger.info(f'{len(ds.data_vars)} variables, {len(ds[time_c])} time steps')
    
    # Track all created collections for catalog creation
    all_collections = []

    for var_name in ds.data_vars:
        logger.debug(f'Iterating over variable {var_name}')
        var_items = []
        da = ds[var_name]

        # Only gridded variables become COGs. Stores written by cog2zarr carry the scalar CRS variable
        # (spatial_ref) as a data variable, which has no time dimension to iterate over.
        if not {time_c, lat_c, lon_c}.issubset(da.dims):
            logger.info(f'Skipping variable {var_name}: not on the ({time_c}, {lat_c}, {lon_c}) grid')
            continue

        for time in da[time_c]:
            dt = time.values.astype('datetime64[s]').item()
            data, tif_file = convert_timeslice_to_cog(da, time, var_name, lat_c, lon_c, args.output)
            
            # Create STAC item for this COG file
            try:
                # Create collection ID
                collection_id = f"{args.concept_id}-{var_name}"
                
                # Create STAC item
                stac_item = create_stac_item_loc(
                    cog_path=tif_file,
                    datetime_obj=dt,
                    var_attrs=data.attrs,
                    global_attrs=ds.attrs,
                    collection_id=collection_id,
                    zarr_url=zarr_url,
                    source=args.source_granule_id
                )
                
                # Add to catalog items list
                var_items.append(stac_item)
                
            except Exception as e:
                logger.warning(f'Failed to create STAC item for {tif_file}: {e}')
        if var_items:
            all_collections.append(create_stac_collection_from_items(var_items, ds.attrs, args.concept_id, var_name))

    # Create and save complete STAC catalog
    if all_collections:
        logger.info(f"Creating STAC catalog from {len(all_collections)} collections...")
        try:
            catalog = create_stac_catalog(
                args.concept_id, 
                all_collections,
                ds.attrs
            )
            
            # Save catalog structure
            catalog.normalize_and_save(
                root_href='output',
                catalog_type=pystac.CatalogType.SELF_CONTAINED
            )
            
            collections = list(catalog.get_collections())
            logger.info(f"Created STAC catalog with {len(collections)} collections")
            for collection in collections:
                item_count = len(list(collection.get_items()))
                logger.info(f"  - {collection.id}: {item_count} items")
            logger.info(f"Catalog saved to: output/catalog.json")
            
        except Exception as e:
            logger.warning(f'Failed to create STAC catalog: {e}')
    else:
        logger.warning("No STAC items created, skipping catalog generation")


def cli_main():
    """Entry point for CLI script"""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'zarr',
        help='S3 URL zarr data to convert'
    )

    parser.add_argument(
        '--zarr-access',
        required=False,
        default='stage',
        choices=['stage', 'mount'],
        help='stage: Download zarr data from S3 to local filesystem; mount: mount S3 to local filesystem'
    )

    parser.add_argument(
        '-t', '--time',
        default='time',
        help='Name of the time coordinate'
    )

    parser.add_argument(
        '--latitude',
        default='latitude',
        help='Name of the latitude coordinate'
    )

    parser.add_argument(
        '--longitude',
        default='longitude',
        help='Name of the longitude coordinate'
    )

    parser.add_argument(
        '-o', '--output',
        required=False,
        default='cog',
        help='Output cog filename prefix'
    )

    parser.add_argument(
        '--concept_id',
        required=True,
        help='Concept ID for STAC collection naming (e.g., "C1276812838-GES_DISC")'
    )

    parser.add_argument(
        '--source-granule-id',
        type=str,
        dest='source_granule_id',
        help='ID of source granule'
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
