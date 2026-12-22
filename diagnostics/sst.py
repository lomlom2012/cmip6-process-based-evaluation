"""
Calculate monthly subpolar North Atlantic (SPNA) sea surface
temperature (SST) time series from CMIP6 historical simulations.

Regional mean SST is calculated on each model's native ocean grid
using grid-cell areas (areacello) as spatial weights.

The SPNA domain follows Krüger et al. (2023):
    Latitude:  45–60°N
    Longitude: 40–15°W

Input variables:
    tos         Monthly sea surface temperature
    areacello   Ocean grid-cell area

Output variable:
    spna_sst    Monthly area-weighted regional SST

Requirements:
    numpy
    xarray
    dask
    cftime
    netCDF4

Example usage:

    python spna_sst.py data/CMIP6/MPI-ESM1-2-LR_*_tos_*.nc \
        --area data/CMIP6/MPI-ESM1-2-LR_areacello.nc \
        --out results/spna_sst/
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr



# Diagnostic parameters


LAT_MIN = 45.0
LAT_MAX = 60.0

LON_MIN = -40.0
LON_MAX = -15.0


def find_coordinates(ds, tos):
    """
    Identify geographic latitude and longitude coordinates
    on rectilinear or curvilinear ocean grids.
    """

    lat_candidates = [
        "lat",
        "latitude",
        "nav_lat",
    ]

    lon_candidates = [
        "lon",
        "longitude",
        "nav_lon",
    ]

    lat = None
    lon = None

    # Search coordinates associated with the SST variable
    for name in lat_candidates:

        if name in tos.coords:
            lat = tos.coords[name]
            break

    for name in lon_candidates:

        if name in tos.coords:
            lon = tos.coords[name]
            break

    # Search the complete dataset if necessary:
    if lat is None:

        for name in lat_candidates:

            if name in ds.variables:
                lat = ds[name]
                break

    if lon is None:

        for name in lon_candidates:

            if name in ds.variables:
                lon = ds[name]
                break

    # Identify additional coordinate names
    if lat is None or lon is None:

        for name in ds.variables:

            coord = ds[name]

            standard_name = coord.attrs.get(
                "standard_name", ""
            )

            if lat is None and standard_name == "latitude":
                lat = coord

            if lon is None and standard_name == "longitude":
                lon = coord

    if lat is None or lon is None:

        raise KeyError(
            "Could not identify geographic latitude "
            "and longitude coordinates."
        )

    # Identify the spatial dimensions of the SST field
    spatial_dims = tuple(
        dim for dim in tos.dims
        if dim != "time"
    )

    if len(spatial_dims) != 2:

        raise ValueError(
            f"Expected two spatial dimensions, "
            f"found {spatial_dims}"
        )

    # Check that geographic coordinates correspond to the SST grid
    if (
        not set(lat.dims).issubset(spatial_dims)
        or not set(lon.dims).issubset(spatial_dims)
        or set(lat.dims + lon.dims) != set(spatial_dims)
    ):

        raise ValueError(
            "Latitude and longitude coordinates are "
            "incompatible with the SST grid."
        )

    return lat, lon, spatial_dims


def prepare(ds, start, end):
    """
    Select monthly SST data for the study period while
    preserving the original model calendar.
    """

    if "tos" not in ds:

        raise KeyError(
            "Expected sea surface temperature variable 'tos'."
        )

    tos = ds["tos"]

    # Standardise the time coordinate name
    if (
        "valid_time" in tos.dims
        and "time" not in tos.dims
    ):

        tos = tos.rename(
            {"valid_time": "time"}
        )

    if "time" not in tos.dims:

        raise KeyError(
            "No time dimension found in the SST field."
        )

    # Select the study period:
    years = tos.time.dt.year

    tos = tos.isel(
        time=(
            (years >= start)
            & (years <= end)
        )
    )

    if tos.sizes["time"] == 0:

        raise ValueError(
            "No SST observations found in the study period."
        )

    # Sort observations chronologically:
    tos = tos.sortby("time")

    # Check for duplicates
    month_id = (
        tos.time.dt.year * 100
        + tos.time.dt.month
    )

    if (
        np.unique(month_id.values).size
        != tos.sizes["time"]
    ):

        raise ValueError(
            "Duplicate monthly SST observations detected."
        )

    return tos


def create_mask(lat, lon):
    """
    Construct a geographical mask for the SPNA region.

    Grid cells are selected according to their centre coordinates.
    """

    # Standardise longitude convention to [-180, 180).
    lon180 = (
        (lon + 180) % 360
    ) - 180

    # Select grid cells within the SPNA domain:
    mask = (
        (lat >= LAT_MIN)
        & (lat <= LAT_MAX)
        & (lon180 >= LON_MIN)
        & (lon180 <= LON_MAX)
    )

    if not bool(mask.any().compute().item()):

        raise ValueError(
            "No grid cells found within the SPNA domain."
        )

    return mask


def validate_area(tos, area, spatial_dims):
    """
    Check that grid-cell areas are compatible with the
    native SST grid.
    """

    # Remove additional singleton dimensions:
    extra_dims = [
        dim for dim in area.dims
        if dim not in spatial_dims
    ]

    for dim in extra_dims:

        if area.sizes[dim] != 1:

            raise ValueError(
                f"Unexpected non-singleton area dimension: {dim}"
            )

        area = area.isel(
            {dim: 0},
            drop=True,
        )

    # Check spatial dimension names
    if set(area.dims) != set(spatial_dims):

        raise ValueError(
            f"Incompatible spatial dimensions: "
            f"tos={spatial_dims}, areacello={area.dims}"
        )

    area = area.transpose(*spatial_dims)

    # Check spatial dimension sizes
    for dim in spatial_dims:

        if area.sizes[dim] != tos.sizes[dim]:

            raise ValueError(
                f"Grid size mismatch along {dim}."
            )

    # Check indexed coordinate alignment
    _, area = xr.align(
        tos.isel(time=0, drop=True),
        area,
        join="exact",
    )

    return area


def area_weighted_mean(
    tos,
    area,
    mask,
    spatial_dims,
):
    """
    Calculate monthly area-weighted regional SST.

    Grid-cell areas within the geographical mask are used
    as weights.
    """

    # Apply mask
    masked_sst = tos.where(mask)

    weights = area.where(mask)

    # Calculate the area-integrated SST:
    numerator = (
        masked_sst * weights
    ).sum(
        dim=spatial_dims,
        skipna=True,
    )

    # Calculate the total selected grid-cell area:
    denominator = weights.sum(
        dim=spatial_dims,
        skipna=True,
    )

    total_area = float(
        denominator.compute().item()
    )

    if (
        not np.isfinite(total_area)
        or total_area <= 0
    ):

        raise ValueError(
            "Invalid total grid-cell area within the SPNA domain."
        )

    # Calculate the regional mean
    spna = numerator / total_area

    return spna.rename("spna_sst")


def calculate(ds, area, args):
    """
    Calculate the monthly SPNA SST time series for
    an individual climate model realisation.
    """

    # Select SST data for the study period
    tos = prepare(
        ds,
        args.start,
        args.end,
    )

    calendar = tos.time.dt.calendar

    # Identify coordinates:
    lat, lon, spatial_dims = find_coordinates(
        ds,
        tos,
    )

    # Construct the regional mask:
    mask = create_mask(
        lat,
        lon,
    )

    # Check the compatibility of the grid-cell areas:
    area = validate_area(
        tos,
        area,
        spatial_dims,
    )

    # Calculate the area-weighted regional mean:
    spna = area_weighted_mean(
        tos,
        area,
        mask,
        spatial_dims,
    )

    # Load the resulting ts:
    spna = spna.compute()

    # Check the proportion of finite output values:
    finite_fraction = float(
        np.isfinite(spna).mean().item()
    )

    if finite_fraction < 0.5:

        raise ValueError(
            "Fewer than 50% of the regional SST values "
            "are finite."
        )

    # Check temporal coverage:
    expected_months = (
        args.end - args.start + 1
    ) * 12

    if spna.sizes["time"] != expected_months:

        print(
            f"  Warning: expected {expected_months} months, "
            f"found {spna.sizes['time']}.",
            flush=True,
        )

    # Construct the output ds
    out = spna.to_dataset(
        name="spna_sst"
    )

    # Assign var metadata
    out["spna_sst"].attrs = {
        "long_name": (
            "Monthly area-weighted subpolar "
            "North Atlantic sea surface temperature"
        ),
        "units": tos.attrs.get("units", ""),
    }

    # Record processing info:
    out.attrs = {
        "title": "Monthly subpolar North Atlantic SST",
        "domain_reference": "Krüger et al. (2023)",
        "latitude_min": LAT_MIN,
        "latitude_max": LAT_MAX,
        "longitude_min": LON_MIN,
        "longitude_max": LON_MAX,
        "spatial_weighting": "Ocean grid-cell area (areacello)",
        "spatial_grid": "Native ocean grid",
        "source_calendar": calendar,
        "start_year": args.start,
        "end_year": args.end,
        "finite_fraction": finite_fraction,
    }

    # Preserve available CMIP6 ids:
    for key in (
        "source_id",
        "variant_label",
        "experiment_id",
        "grid_label",
    ):

        if key in ds.attrs:
            out.attrs[key] = ds.attrs[key]

    return out


def output_filename(path, start, end):
    """
    Construct the output filename while retaining
    model and ensemble member identifiers.
    """

    stem = path.stem

    if "_tos_" in stem:

        prefix = stem.split("_tos_", 1)[0]

    elif stem.endswith("_tos"):

        prefix = stem[:-4]

    else:

        prefix = stem

    return (
        f"{prefix}_SPNA_SST_monthly_"
        f"{start}-{end}.nc"
    )


def main():
    """Parse command-line arguments and process input files."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Monthly CMIP6 SST NetCDF file(s)",
    )

    parser.add_argument(
        "--area",
        required=True,
        type=Path,
        help="Corresponding ocean grid-cell area NetCDF file",
    )

    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory",
    )

    parser.add_argument(
        "--start",
        type=int,
        default=1980,
        help="First year of the study period",
    )

    parser.add_argument(
        "--end",
        type=int,
        default=2014,
        help="Last year of the study period",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files",
    )

    args = parser.parse_args()

    # Validate study period
    if args.start > args.end:

        parser.error(
            "Start year must not exceed end year."
        )

    # create out dir
    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    jobs = {}

    # Remove duplicate input paths and check conflicts:
    for path in dict.fromkeys(
        p.resolve() for p in args.inputs
    ):

        dest = args.out / output_filename(
            path,
            args.start,
            args.end,
        )

        if dest in jobs:

            parser.error(
                f"Multiple inputs produce the same output: "
                f"{dest.name}"
            )

        if dest.exists() and not args.overwrite:

            print(
                f"Skipping existing output: {dest.name}",
                flush=True,
            )

            continue

        jobs[dest] = path

    # Open the grid-cell area file:
    with xr.open_dataset(args.area) as ds_area:

        if "areacello" not in ds_area:

            raise KeyError(
                "Expected grid-cell area variable 'areacello'."
            )

        area = ds_area["areacello"].load()

        # Process each ensemble member independently:
        for dest, path in jobs.items():

            print(
                f"Processing {path.name}",
                flush=True,
            )

            with xr.open_dataset(
                path,
                chunks={"time": 12},
            ) as ds:

                # Check model identifiers when avail:
                model = ds.attrs.get("source_id")
                area_model = ds_area.attrs.get("source_id")

                if (
                    model
                    and area_model
                    and model != area_model
                ):

                    raise ValueError(
                        f"Model mismatch: "
                        f"tos={model}, areacello={area_model}"
                    )

                # Check grid identifiers:
                grid = ds.attrs.get("grid_label")
                area_grid = ds_area.attrs.get("grid_label")

                if (
                    grid
                    and area_grid
                    and grid != area_grid
                ):

                    raise ValueError(
                        f"Grid mismatch: "
                        f"tos={grid}, areacello={area_grid}"
                    )

                out = calculate(
                    ds,
                    area,
                    args,
                )

            # Record source filenames without directory paths
            out.attrs["source_tos"] = path.name
            out.attrs["source_areacello"] = args.area.name

            # Apply NetCDF compression
            encoding = {
                "spna_sst": {
                    "zlib": True,
                    "complevel": 4,
                    "shuffle": True,
                }
            }

            # save only after file has been fully written 
            with TemporaryDirectory(
                dir=args.out
            ) as tmp:

                staged = Path(tmp) / dest.name

                out.to_netcdf(
                    staged,
                    engine="netcdf4",
                    encoding=encoding,
                )

                staged.replace(dest)

            print(
                f"Saved {dest.name} "
                f"({out.sizes['time']} months)",
                flush=True,
            )


if __name__ == "__main__":
    main()