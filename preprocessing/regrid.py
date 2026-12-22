"""
Regrids daily climate data onto a common regular latitude–longitude grid
using bilinear interpolation.

Supports ERA5 and CMIP6 data on rectilinear grids, including surface
variables and pressure-level variables.

Requirements:
    numpy
    xarray
    xesmf
    netCDF4

Example usage:

    python regrid.py data/ERA5/era5_wind.nc \
        --var u \
        --name u850 \
        --level 850 \
        --grid -58 -2 17 73 2 \
        --period DJF \
        --out data/regridded/

For surface variables, omit --level.

Input files must already cover the intended period.
No unit conversion or temporal aggregation is performed.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr


def axis(start, end, step):
    """Generate grid-cell centres and bounds from domain edges."""

    if step <= 0 or end <= start:
        raise ValueError("Use ascending grid edges and positive spacing")

    count = round((end - start) / step)

    if count < 1 or abs(count * step - (end - start)) > 1e-7:
        raise ValueError("Grid width must be a multiple of spacing")

    edges = np.linspace(start, end, count + 1)
    bounds = np.column_stack([edges[:-1], edges[1:]])

    return bounds.mean(axis=1), bounds


def select(ds, var, level):
    """
    Select the requested variable and optionally a pressure level.

    Standardise ERA5 and CMIP6 coordinate names and account for
    pressure levels expressed in either Pa or hPa.
    """

    field = ds[var]

    aliases = {
        "latitude": "lat",
        "longitude": "lon",
        "valid_time": "time",
    }

    field = field.rename({
        k: v for k, v in aliases.items() if k in field.dims
    })

    if level is not None:

        key, = [
            k for k in ("pressure_level", "plev", "level")
            if k in field.coords
        ]

        p = field[key]

        units = str(p.attrs.get("units", "")).strip().lower()
        values = np.atleast_1d(p.values).astype(float)

        match = np.zeros(values.shape, dtype=bool)

        if units in ("pa", "pascal", "pascals", ""):
            match |= abs(values - level * 100) <= 1

        if units in (
            "hpa", "hectopascal", "hectopascals",
            "mb", "mbar", "millibar", "millibars", "",
        ):
            match |= abs(values - level) <= 0.01

        if match.sum() != 1:
            raise ValueError(
                f"Expected one level at {level} hPa, "
                f"found {match.sum()}"
            )

        if p.ndim:
            field = field.isel(
                {p.dims[0]: int(match.argmax())},
                drop=True,
            )

    return field.transpose("time", "lat", "lon")


def interpolate(values, remap):
    """
    Regrid a batch of data while accounting for missing values.

    """

    valid = np.isfinite(values)

    numerator = remap(
        np.ascontiguousarray(
            np.where(valid, values, 0),
            dtype=float,
        )
    )

    weights = remap(
        np.ascontiguousarray(valid, dtype=float)
    )

    weights = np.where(np.isfinite(weights), weights, 0)

    mean = np.full(weights.shape, np.nan)

    np.divide(
        numerator,
        weights,
        out=mean,
        where=weights > 0,
    )

    return mean, weights.clip(0, 1)


def process(path, dest, args):
    """Regrid an individual NetCDF file and save the output."""

    import xesmf as xe

    # Construct the target grid
    west, east, south, north, step = args.grid

    lat, ybounds = axis(south, north, step)
    lon, xbounds = axis(west, east, step)

    target = xr.Dataset(
        coords={
            "lat": lat,
            "lon": lon,
        }
    )

    with xr.open_dataset(path) as ds:

        field = select(ds, args.var, args.level)

        # Standardise coordinates
        y = field.lat.values
        x = (field.lon.values.astype(float) + 180) % 360 - 180

        for coord in (y, x):
            if (
                coord.ndim != 1
                or not np.isfinite(coord).all()
                or np.unique(coord).size != coord.size
            ):
                raise ValueError(
                    "Expected unique, finite 1D coordinates"
                )

        iy = y.argsort()
        ix = x.argsort()

        source = xr.Dataset(
            coords={
                "lat": y[iy],
                "lon": x[ix],
            }
        )

        # Construct the bilinear regridder
        remap = xe.Regridder(
            source,
            target,
            "bilinear",
            unmapped_to_nan=True,
        )

        # check target grid
        test = remap(np.ones((len(y), len(x))))

        if not np.isfinite(test).all() or test.min() < 0.999:
            raise ValueError(
                f"{path.name} does not span all target centres"
            )

        # select requested months
        days = np.arange(field.sizes["time"])

        if args.period == "DJF":
            days = days[
                np.isin(field.time.dt.month.values, [12, 1, 2])
            ]

        if not days.size:
            raise ValueError("No selected days")

        # output array allocation
        out = np.empty(
            (days.size, lat.size, lon.size),
            dtype="float32",
        )

        coverage = np.empty_like(out)

        # batch-processing to fit into memory
        offset = 0

        breaks = np.flatnonzero(np.diff(days) != 1) + 1

        for run in np.split(days, breaks):

            stop = int(run[-1]) + 1

            for start in range(int(run[0]), stop, 128):

                block = field.isel(
                    time=slice(start, min(start + 128, stop))
                ).values

                part = slice(offset, offset + len(block))

                out[part], coverage[part] = interpolate(
                    block[:, iy, :][:, :, ix],
                    remap,
                )

                offset += len(block)

        # preserve original attrs
        target["time"] = ("time", field.time.values[days])

        attrs = {
            k: field.attrs[k]
            for k in (
                "units",
                "standard_name",
                "long_name",
                "cell_methods",
            )
            if k in field.attrs
        }

    # output dataset
    dims = ("time", "lat", "lon")

    target[args.name] = (dims, out, attrs)

    target["valid_coverage"] = (
        dims,
        coverage,
        {
            "units": "1",
            "long_name": (
                "Sum of bilinear weights for finite source values"
            ),
        },
    )

    # coordinate bounds
    for key, bounds, units in [
        ("lat", ybounds, "degrees_north"),
        ("lon", xbounds, "degrees_east"),
    ]:

        target[key].attrs.update(
            units=units,
            bounds=key + "_bnds",
        )

        target[key + "_bnds"] = (
            (key, "bnds"),
            bounds,
        )

    
    target.attrs.update(
        source_file=path.name,
        source_variable=args.var,
        regridding="bilinear",
        xesmf_version=xe.__version__,
        period=args.period,
    )

    if args.level is not None:
        target.attrs["pressure_hPa"] = args.level

    # Netcdf compression
    encoding = {
        k: {
            "zlib": True,
            "complevel": 4,
        }
        for k in (args.name, "valid_coverage")
    }

    # Save only after the NetCDF file has been fully written
    with TemporaryDirectory(dir=dest.parent) as directory:

        staged = Path(directory) / dest.name

        target.to_netcdf(
            staged,
            engine="netcdf4",
            encoding=encoding,
        )

        staged.replace(dest)

    print(dest.name, days.size, "days")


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
        help="Input NetCDF file(s)",
    )

    parser.add_argument(
        "--var",
        required=True,
        help="Input variable name",
    )

    parser.add_argument(
        "--name",
        help="Output variable name. Defaults to input name.",
    )

    parser.add_argument(
        "--level",
        type=float,
        help="Pressure level in hPa",
    )

    parser.add_argument(
        "--period",
        required=True,
        choices=["DJF", "all_days"],
        help="Temporal selection",
    )

    parser.add_argument(
        "--grid",
        required=True,
        nargs=5,
        type=float,
        metavar=("WEST", "EAST", "SOUTH", "NORTH", "STEP"),
        help="Target grid edges and spatial resolution in degrees",
    )

    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory",
    )

    args = parser.parse_args()

    args.name = args.name or args.var

    if args.name in {
        "valid_coverage",
        "time",
        "lat",
        "lon",
        "lat_bnds",
        "lon_bnds",
    }:
        parser.error("Reserved output variable name")

    args.out.mkdir(parents=True, exist_ok=True)

    level = (
        ""
        if args.level is None
        else f"_{args.level:g}hPa"
    )

    jobs = {}

    # Remove duplicate input 
    for path in dict.fromkeys(p.resolve() for p in args.inputs):

        dest = args.out / (
            f"{path.stem}_{args.name}{level}_"
            f"{args.grid[-1]:g}deg_{args.period}.nc"
        )

        if dest.exists() or dest in jobs:
            parser.error(
                f"Output collision at {dest.name}. "
                "Choose a separate output directory."
            )

        jobs[dest] = path

    # Process all input files...
    for dest, path in jobs.items():
        process(path, dest, args)


if __name__ == "__main__":
    main()