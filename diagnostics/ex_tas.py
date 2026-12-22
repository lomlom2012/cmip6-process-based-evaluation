"""
Calculate extreme temperature indices for ERA5 and CMIP6.

Input data must contain daily maximum, minimum and mean
near-surface temperature previously regridded to a common
2° × 2° grid using regrid.py.

Evaluation period:
    1980–2014

Percentile reference period:
    1981–2010

Monthly temperature indices:
    TXx, TXn, TNx, TNn and DTR.

Annual temperature indices:
    TX90p, TX10p, TN90p, TN10p, ID, FD, SU, TR,
    WSDI, CSDI and GSL.

Additional output variables:
    Calendar-day percentile thresholds and validity masks.

Required packages:
    numpy
    xarray
    netCDF4
    cftime

Example usage:

    python temperature_extremes.py \
        --source ERA5 \
        --tasmax data/ERA5_tasmax_2deg.nc \
        --tasmin data/ERA5_tasmin_2deg.nc \
        --tas data/ERA5_tas_2deg.nc \
        --out results/temperature_extremes/
"""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr


def load(path, name):
    """
    Load daily temperature data, validate spatial and temporal
    coordinates and convert temperatures to degrees Celsius.
    """

    with xr.open_dataset(path) as ds:

        # Select the requested temperature var
        a = (
            ds[name]
            .reset_coords(drop=True)
            .transpose("time", "lat", "lon")
        )

        # Select the evaluation period
        a = a.isel(
            time=a.time.dt.year.isin(
                range(1980, 2015)
            )
        ).sortby("time")

        # Standardise timestamps to daily dates
        t = a.time.dt.floor("D")

        # Account for 360-day calendars
        end = (
            "2014-12-30"
            if t.dt.calendar == "360_day"
            else "2014-12-31"
        )

        # Validate daily coverage
        if (
            t.size < 3
            or xr.infer_freq(t) != "D"
            or str(t.values[0])[:10] != "1980-01-01"
            or str(t.values[-1])[:10] != end
        ):

            raise ValueError(
                f"{path.name}: expected daily coverage "
                "for 1980-2014"
            )

        # Validate the common spatial resolution:
        for dim in ("lat", "lon"):

            if (
                a.sizes[dim] < 2
                or not np.allclose(
                    np.diff(a[dim]),
                    2.0,
                )
            ):

                raise ValueError(
                    f"{path.name}: expected ascending "
                    f"2-degree {dim}"
                )

        # Identify the original tas units
        unit = (
            a.attrs.get("units", "")
            .lower()
            .strip()
        )

        a = a.assign_coords(
            time=t
        ).load()

        # Convert K to degrees C
        if unit in (
            "k",
            "kelvin",
            "degk",
        ):

            a = a - 273.15

        elif unit not in (
            "c",
            "degc",
            "°c",
            "celsius",
            "degrees_celsius",
            "degree_celsius",
        ):

            raise ValueError(
                f"{path.name}: unknown temperature units "
                f"{unit!r}"
            )

        return a.astype("float32")


def calendar_days(t):
    """
    Assign each timestamp a calendar-day index that remains
    consistent across years.

    Gregorian calendars retain a separate slot for 29 February,
    preventing a shift in calendar-day thresholds after February.
    """

    cal = t.dt.calendar

    # Define calendar-specific month lengths
    if cal == "360_day":

        lengths = [30] * 12

    else:

        feb = (
            28
            if cal in ("noleap", "365_day")
            else 29
        )

        lengths = [
            31, feb, 31, 30,
            31, 30, 31, 31,
            30, 31, 30, 31,
        ]

    # Calculate the starting index of each month
    offsets = np.cumsum(
        [0] + lengths
    )

    # Construct zero-based calendar-day indices
    days = (
        offsets[t.dt.month.values - 1]
        + t.dt.day.values
        - 1
    )

    return days, sum(lengths)


def thresholds(values, days, size, base):
    """
    Calculate calendar-day 10th and 90th percentile thresholds.

    A centred five-day moving window is pooled across all
    baseline years. Windows wrap across calendar-year boundaries.

    """

    # Allocate percentile threshold arrays
    q = np.empty(
        (2, size, *values.shape[1:]),
        dtype="float32",
    )

    for i in range(size):

        # Calculate calendar-day distance
        dist = np.abs(
            days - i
        )

        circular_distance = np.minimum(
            dist,
            size - dist,
        )

        # Select the centred five-day baseline window
        sample = values[
            base & (circular_distance <= 2)
        ]

        # Calculate grid-cell percentile thresholds
        q[:, i] = np.nanquantile(
            sample,
            [0.1, 0.9],
            axis=0,
            method="linear",
        )

    return q


def runs(mask):
    """
    Identify runs of at least six consecutive days.

    Returns the total number of days belonging to qualifying
    runs and a Boolean array identifying their starting dates.
    """

    # Identify complete six-day windows
    windows = np.lib.stride_tricks.sliding_window_view(
        mask,
        6,
        axis=0,
    )

    six = windows.all(axis=-1)

    # Identify the first qualifying window of each run
    starts = six.copy()

    starts[1:] &= ~mask[:-6]

    # A run of length L contains L - 5 six-day windows
    # Add five days for each distinct qualifying run
    count = (
        six.sum(axis=0)
        + 5 * starts.sum(axis=0)
    )

    return count, starts


def growing_season(mean, months):
    """
    Calculate Northern Hemisphere growing season length.

    The growing season begins with the first occurrence of
    six consecutive days with daily mean temperature above 5°C.

    It ends at the first occurrence beginning on or after
    1 July of six consecutive days below 5°C.
    """

    # Identify qualifying warm and cold spells
    warm = runs(mean > 5.0)[1]
    cold = runs(mean < 5.0)[1]

    # Exclude cold spells beginning before July
    cold[
        months[:len(cold)] < 7
    ] = False

    # Identify the first qualifying start and end dates
    start = warm.argmax(axis=0)
    end = cold.argmax(axis=0)

    # Both conditions are satisfied in the correct order:
    valid = (
        warm.any(axis=0)
        & cold.any(axis=0)
        & (end > start)
    )

    return np.where(
        valid,
        end - start,
        np.nan,
    )


def calculate(tx, tn, tg):
    """
    Calculate monthly and annual temperature indices.

    Parameters::
    
    tx : xarray.DataArray
        Daily maximum temperature in degrees Celsius.
    tn : xarray.DataArray
        Daily minimum temperature in degrees Celsius.
    tg : xarray.DataArray
        Daily mean temperature in degrees Celsius.
    """

    # Require identical spatial and temporal coordinates
    tx, tn, tg = xr.align(
        tx,
        tn,
        tg,
        join="exact",
    )

   
    # Calendar and baseline information
   

    t = tx.time

    days, size = calendar_days(t)

    years = t.dt.year.values
    months = t.dt.month.values

    base = (
        (years >= 1981)
        & (years <= 2010)
    )

    # Extract temperature arrays
    x = tx.values
    n = tn.values
    g = tg.values

    
    # Calendar-day percentile thresholds
   

    x10, x90 = thresholds(
        x,
        days,
        size,
        base,
    )

    n10, n90 = thresholds(
        n,
        days,
        size,
        base,
    )

    limits = {
        "tx10": x10,
        "tx90": x90,
        "tn10": n10,
        "tn90": n90,
    }

    
    # Initialise output dataset
    

    out = xr.Dataset(
        coords={
            "year": np.unique(years),
            "month": np.arange(1, 13),
            "dayofyear": np.arange(1, size + 1),
            "lat": tx.lat,
            "lon": tx.lon,
        }
    )

    spatial = ("lat", "lon")

    # Store percentile thresholds and validity masks:
    for name, q in limits.items():

        out[name] = (
            ("dayofyear", *spatial),
            q,
            {"units": "degC"},
        )

        out["valid_" + name] = (
            ("dayofyear", *spatial),
            np.isfinite(q).astype("int8"),
        )

 
    # Monthly and annual temperature indices
   

    monthly = []
    annual = []

    for year in out.year.values:

        # Select the current calendar year:
        sel = years == year

        a = x[sel]
        b = n[sel]
        m = months[sel]
        d = days[sel]

        
        # Monthly indices
      

        row = []

        for month in range(1, 13):

            hi = a[m == month]
            lo = b[m == month]

            row.append([

                # TXx: maximum daily maximum temperature
                np.nanmax(hi, axis=0),

                # TXn: minimum daily maximum temperature
                np.nanmin(hi, axis=0),

                # TNx: maximum daily minimum temperature
                np.nanmax(lo, axis=0),

                # TNn: minimum daily minimum temperature
                np.nanmin(lo, axis=0),

                # DTR: mean daily temperature range
                np.nanmean(hi - lo, axis=0),

            ])

        monthly.append(row)

       
        # Annual absolute threshold indices
      
        stats = {

            # Icing days
            "ID": (a < 0.0).sum(axis=0),

            # Frost days
            "FD": (b < 0.0).sum(axis=0),

            # Summer days
            "SU": (a > 25.0).sum(axis=0),

            # Tropical nights
            "TR": (b > 20.0).sum(axis=0),

            # Growing season length
            "GSL": growing_season(
                g[sel],
                m,
            ),
        }

        # Annual percentile-based indices
     

        for name, q in limits.items():

            # Select maximum or minimum temperature
            values = (
                a
                if name.startswith("tx")
                else b
            )

            # Match each day to its calendar-day threshold
            limit = q[d]

            # Identify valid temperature-threshold pairs
            valid = (
                np.isfinite(values)
                & np.isfinite(limit)
            )

            # Identify threshold exceedances
            if name.endswith("90"):

                hit = (
                    values > limit
                ) & valid

            else:

                hit = (
                    values < limit
                ) & valid

            # Calculate the percentage of valid days:
            den = valid.sum(axis=0)

            stats[name.upper() + "p"] = (
                100.0
                * hit.sum(axis=0)
                / np.where(den, den, np.nan)
            )

            # Warm spell duration index
            if name == "tx90":

                stats["WSDI"] = runs(hit)[0]

            # Cold spell duration index
            if name == "tn10":

                stats["CSDI"] = runs(hit)[0]

        annual.append(stats)


    # Storing monthly indices
  

    monthly = np.asarray(
        monthly,
        dtype="float32",
    )

    monthly_names = (
        "TXx",
        "TXn",
        "TNx",
        "TNn",
        "DTR",
    )

    for i, name in enumerate(monthly_names):

        out[name] = (
            ("year", "month", *spatial),
            monthly[:, :, i],
            {"units": "degC"},
        )

    
    # Storing annual indices
    

    for name in annual[0]:

        pct = name.endswith("p")

        dtype = (
            "float32"
            if pct or name == "GSL"
            else "int16"
        )

        data = np.asarray(
            [r[name] for r in annual],
            dtype=dtype,
        )

        out[name] = (
            ("year", *spatial),
            data,
            {
                "units": "%" if pct else "days"
            },
        )

   
    # Processing metadata


    out.attrs.update(
        analysis_period="1980-2014",
        baseline_period_for_percentiles="1981-2010",
        calendar_used=t.dt.calendar,
        percentile_window_days=5,
        spell_length_days=6,
        bootstrap="none",
        spell_boundary="calendar year",
    )

    return out


def main():
    """Parse command-line arguments and process input files."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--tasmax",
        type=Path,
        required=True,
        help="Daily maximum temperature NetCDF file",
    )

    parser.add_argument(
        "--tasmin",
        type=Path,
        required=True,
        help="Daily minimum temperature NetCDF file",
    )

    parser.add_argument(
        "--tas",
        type=Path,
        required=True,
        help="Daily mean temperature NetCDF file",
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory",
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Dataset identifier, e.g. ERA5 or MODEL_r1i1p1f1",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files",
    )

    args = parser.parse_args()

    # Identify the model and ensemble member
    match = re.fullmatch(
        r"([^/]+)_(r\d+i\d+p\d+f\d+)",
        args.source,
    )

    if args.source != "ERA5" and not match:

        parser.error(
            "Use ERA5 or MODEL_MEMBER for --source"
        )

    if match:

        model, member = match.groups()

    else:

        model = "ERA5"
        member = ""

    # Create the output directory
    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Construct the output filename
    dest = args.out / (
        f"{args.source}_ETCCDI_temp_indices_maps_"
        "1980_2014_baseline_1981_2010.nc"
    )

    if dest.exists() and not args.overwrite:

        raise FileExistsError(
            f"Output already exists: {dest}"
        )

   
    # Load daily temperature fields
   
    fields = []

    for key in ("tasmax", "tasmin", "tas"):

        path = getattr(args, key)

        # Check ensemble member identifiers when available
        tag = re.search(
            r"(?:^|_)(r\d+i\d+p\d+f\d+)(?:_|$)",
            path.stem,
        )

        if tag and tag[1] != member:

            parser.error(
                f"Member mismatch in {path.name}"
            )

        print(
            f"Loading {path.name}",
            flush=True,
        )

        fields.append(
            load(path, key)
        )

    
    # Calculate temperature indices
    

    print(
        f"Calculating indices for {args.source}",
        flush=True,
    )

    out = calculate(*fields)

    # Record input filenames without directory paths
    out.attrs.update(
        model=model,
        member=member,
        TX_file=args.tasmax.name,
        TN_file=args.tasmin.name,
        TG_file=args.tas.name,
    )

    # Apply NetCDF compression
    encoding = {
        v: {
            "zlib": True,
            "complevel": 4,
        }
        for v in out.data_vars
    }

    # Save only after the netcdf has been fully written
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
        f"Saved {dest.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()