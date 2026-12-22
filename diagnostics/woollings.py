"""
Calculate daily North Atlantic jet diagnostics following Woollings et al.
(2010) using ERA5 or CMIP6 zonal wind data.

The diagnostic is applied to the zonal mean of the vertically averaged
700 and 850 hPa zonal wind over the North Atlantic sector
(60°W–0°, 15–75°N).


Requirements:
    numpy
    pandas
    xarray
    dask
    cftime
    netCDF4
    jsmetrics

Example usage:

    python woollings.py data/ERA5/era5_wind.nc \
        --out results/woollings/

    python woollings.py data/CMIP6/ua/*.nc \
        --out results/woollings/
"""

import argparse
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr

from jsmetrics.metrics.jet_statistics import woollings_et_al_2010


def prepare(ds, var):
    """
    Standardise variable and coordinate names, select pressure levels
    and extract the North Atlantic domain.
    """

    # Identify the zonal wind variable.
    if var is None:

        names = [
            v for v in ("ua", "u")
            if v in ds.data_vars
        ]

        if len(names) != 1:
            raise ValueError(
                "Specify the zonal wind variable with --var"
            )

        var = names[0]

    u = ds[var]

    # Standardise coordinate names across ERA5 and CMIP6:
    aliases = {
        "time": ("time", "valid_time"),
        "lat": (
            "lat", "latitude", "nav_lat", "nav_latitude"
        ),
        "lon": (
            "lon", "longitude", "nav_lon", "nav_longitude"
        ),
        "plev": (
            "plev", "pressure_level", "pressure",
            "level", "lev", "pfull"
        ),
    }

    for key, options in aliases.items():

        name = next(
            (
                n for n in options
                if n in u.coords and u[n].ndim == 1
            ),
            None,
        )

        if name is None:
            raise ValueError(
                f"Missing 1D coordinate for {key}"
            )

        dim = u[name].dims[0]

        if dim != name:
            u = u.swap_dims({dim: name})

        if name != key:
            u = u.rename({name: key})

    u = u.reset_coords(drop=True).transpose(
        "time", "plev", "lat", "lon"
    )

    # Convert pressure coordinates to hpa
    p = u.plev.values.astype(float)

    units = str(
        u.plev.attrs.get("units", "")
    ).strip().lower()

    if units in ("pa", "pascal", "pascals") or (
        not units and p.max() > 2000
    ):
        p = p / 100

    elif units not in (
        "", "hpa", "hectopascal", "hectopascals",
        "mb", "mbar", "millibar", "millibars",
    ):
        raise ValueError(
            f"Unrecognised pressure units {units}"
        )

    # Select 700 and 850 hPa (with a tolerance) 
    indices = []

    for level in (700, 850):

        hits = np.flatnonzero(
            abs(p - level) <= 2
        )

        if len(hits) != 1:
            raise ValueError(
                f"Expected one level within 2 hPa of {level} hPa"
            )

        indices.append(int(hits[0]))

    # Standardise longitudes to the range [-180, 180)
    lon = (
        u.lon.values.astype(float) + 180
    ) % 360 - 180

    # Select the North Atlantic sector.
    u = u.assign_coords(lon=lon).isel(
        plev=indices,
        lat=np.flatnonzero(
            (u.lat.values >= 15) &
            (u.lat.values <= 75)
        ),
        lon=np.flatnonzero(
            (lon >= -60) &
            (lon <= 0)
        ),
    )

    # Check spatial coordinates:
    for coord in ("lat", "lon"):

        if (
            u.sizes[coord] < 2
            or not u.indexes[coord].is_unique
        ):
            raise ValueError(
                f"Insufficient or duplicate {coord} "
                "coordinates in sector"
            )

    return u.sortby("lat")


def daily(u, args):
    """
    Select the study period and ensure a continuous daily time axis
    """

    years = u.time.dt.year

    u = u.isel(
        time=(
            (years >= args.start) &
            (years <= args.end)
        )
    )

    if not u.sizes["time"]:
        raise ValueError(
            "No days in study period"
        )

    calendar = u.time.dt.calendar

    # consolidate calendars:
    if calendar == "360_day" or args.native_calendar:

        u = u.assign_coords(
            time=u.time.dt.floor("D")
        )

        if xr.infer_freq(u.time) != "D":
            raise ValueError(
                "Expected consecutive daily dates "
                "on the native calendar"
            )

        return u

    # Convert remaining calendars to daily dates
    dates = pd.to_datetime(
        u.time.dt.strftime("%Y-%m-%d").values
    )

    if (
        not dates.is_unique
        or not dates.is_monotonic_increasing
    ):
        raise ValueError(
            "Expected unique dates in ascending order"
        )

    u = u.assign_coords(time=dates)

    # Identify and interpolate missing dates:
    full = pd.date_range(
        dates[0],
        dates[-1],
        freq="D",
    )

    if len(full) != len(dates):

        print(
            f"Interpolating {len(full) - len(dates)} "
            "missing Gregorian dates"
        )

        u = u.interp(time=full)

    return u


def calculate(ds, args):
    """
    Calculate daily jet latitude, jet speed and jet latitude anomalies
    using the Woollings et al. (2010) diagnostic.
    """

    # Standardise input data
    u = prepare(ds, args.var)

    calendar = u.time.dt.calendar

    # Select the study period and process the time coordinate
    u = daily(
        u.chunk({"time": 365}),
        args,
    )

    # Calculate the mean zonal wind at 700 and 850 hPa,
    # & the zonal mean over the Atlantic sector
    profile = (
        u.mean("plev")
        .astype("float32")
        .mean("lon")
        .load()
    )


    data = (
        profile.rename("ua")
        .to_dataset()
        .expand_dims(lon=[0.0])
    )

    # Apply the Woollings et al. (2010) diagnostic
    result = woollings_et_al_2010(
        data,
        window_size=61,
        filter_freq=args.filter_freq,
    )

    # extract daily jet latitude.
    lat = (
        result.jet_lat
        .squeeze(drop=True)
        .transpose("time")
    )

    out = lat.to_dataset(name="jet_lat")

    # Remove the day-of-year climatology from jet latitude
    grouped = lat.groupby("time.dayofyear")

    out["jet_lat_anom"] = (
        grouped - grouped.mean("time")
    )

    # extract daily jet speed
    out["jet_speed"] = (
        result.jet_speed
        .squeeze(drop=True)
        .transpose("time")
    )

    # remove aux coords
    out = out.reset_coords(drop=True)

    out.jet_lat.attrs = {
        "units": "degrees_north",
        "long_name": "Daily jet latitude",
    }

    out.jet_lat_anom.attrs = {
        "units": "degrees_north",
        "long_name": (
            "Jet latitude minus study-period "
            "day-of-year mean"
        ),
    }

    out.jet_speed.attrs = {
        "units": "m s-1",
        "long_name": "Daily jet speed",
    }

    # add attrs
    out.attrs = dict(
        title="Woollings et al. (2010) daily jet diagnostics",
        domain="60W to 0, 15N to 75N, grid centres",
        vertical="Mean of 700 and 850 hPa zonal wind",
        source_variable=u.name,
        source_calendar=calendar,
        calendar_handling=(
            "native"
            if args.native_calendar or calendar == "360_day"
            else "Gregorian daily with linear interpolation across gaps"
        ),
        jsmetrics_version=version("jsmetrics"),
        window_size=61,
        filter_freq=args.filter_freq,
        filter_type="Lanczos low-pass",
    )

    return out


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
        "--out",
        required=True,
        type=Path,
        help="Output directory",
    )

    parser.add_argument(
        "--var",
        help="Zonal wind variable. Automatically detects ua or u.",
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
        "--filter-freq",
        type=int,
        default=36,
        help="Lanczos filter frequency in days",
    )

    parser.add_argument(
        "--native-calendar",
        action="store_true",
        help="Preserve native calendar dates and reject gaps",
    )

    args = parser.parse_args()

    # Validate processing parameters.
    if args.start > args.end:
        parser.error(
            "Start year must not exceed end year"
        )

    if not 0 < args.filter_freq < 61:
        parser.error(
            "Filter frequency must be between 1 and 60 days"
        )

    # output directory:
    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    jobs = {}

    # remove duplicate input paths
    for path in dict.fromkeys(
        p.resolve() for p in args.inputs
    ):

        stem = path.stem

        if "_ua_" in stem:
            name = stem.replace(
                "_ua_", "_woollings_", 1
            )
        else:
            name = stem + "_woollings"

        dest = args.out / (name + ".nc")

        if dest.exists() or dest in jobs:
            parser.error(
                f"Output conflict for {dest.name}. "
                "Use a separate output directory."
            )

        jobs[dest] = path

    # Process each input file independently:
    for dest, path in jobs.items():

        print(
            f"Processing {path.name}",
            flush=True,
        )

        with xr.open_dataset(
            path,
            chunks={
                "time": 365,
                "valid_time": 365,
            },
        ) as ds:

            out = calculate(ds, args)

        out.attrs["source_file"] = path.name

        # Apply compression:
        encoding = {
            v: {
                "dtype": "f4",
                "zlib": True,
                "complevel": 4,
                "shuffle": True,
            }
            for v in out.data_vars
        }

        # Save after writing 
        with TemporaryDirectory(dir=args.out) as tmp:

            staged = Path(tmp) / dest.name

            out.to_netcdf(
                staged,
                engine="netcdf4",
                encoding=encoding,
            )

            staged.replace(dest)

        print(
            f"Saved {dest.name} "
            f"({out.sizes['time']} days)"
        )


if __name__ == "__main__":
    main()