"""
Calculate annual extreme precipitation indices for ERA5 and CMIP6.

Input data must contain daily precipitation previously regridded
to a common 2° × 2° grid using regrid.py.

Evaluation period:
    1980-2014

Percentile reference period:
    1981-2010

Wet-day threshold:
    1 mm/day

Annual precipitation indices:
    Rx1day, Rx5day, R5mm, R10mm, R20mm, R50mm,
    CDD, CWD, R95p, R99p and SDII.

Additional output variables:
    p95_wetday    Wet-day 95th percentile
    p99_wetday    Wet-day 99th percentile
    valid95       Valid 95th percentile mask
    valid99       Valid 99th percentile mask

Requirements:
    numpy
    xarray
    netCDF4
    cftime

Example usage:

    python precipitation_extremes.py \
        data/regridded/CMIP6/*_pr_*.nc \
        --out results/precipitation_extremes/
"""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr


def prepare(ds, var):
    """
    Standardise precipitation data, select the evaluation period
    and convert precipitation to millimetres per day.
    """

    # Identify the precip variable
    names = (
        [var]
        if var
        else [
            v for v in (
                "pr",
                "tp",
                "precip",
                "precipitation",
            )
            if v in ds.data_vars
        ]
    )

    if len(names) != 1:

        raise ValueError(
            "Specify one precipitation variable with --var"
        )

    p = ds[names[0]]

    # Standardise coordinate names
    aliases = {
        "valid_time": "time",
        "latitude": "lat",
        "longitude": "lon",
    }

    p = p.rename({
        k: v for k, v in aliases.items()
        if k in p.dims
    })

    p = (
        p.reset_coords(drop=True)
        .transpose("time", "lat", "lon")
        .sortby("time")
    )

    # Validate the spatial resolution
    for dim in ("lat", "lon"):

        if (
            p.sizes[dim] < 2
            or not np.allclose(
                np.diff(p[dim]),
                2.0,
            )
        ):

            raise ValueError(
                f"Expected ascending 2-degree {dim}"
            )

    # Select the evaluation period
    p = p.isel(
        time=p.time.dt.year.isin(
            range(1980, 2015)
        )
    )

    # Validate continuous daily coverage
    dates = p.time.dt.floor("D")

    if (
        dates.size < 3
        or xr.infer_freq(dates) != "D"
        or dates.dt.strftime(
            "%Y-%m-%d"
        ).values[0] != "1980-01-01"
        or dates.dt.strftime(
            "%Y-%m-%d"
        ).values[-1] != (
            "2014-12-30"
            if dates.dt.calendar == "360_day"
            else "2014-12-31"
        )
    ):

        raise ValueError(
            "Expected consecutive daily data for all of 1980-2014"
        )

    # Identify the original precip units
    unit = (
        p.attrs.get("units", "")
        .lower()
        .strip()
        .replace("**", "^")
    )

    # Convert precipitation flux to mm/day
    if unit in (
        "kg m-2 s-1",
        "kg m^-2 s^-1",
        "kg/m^2/s",
        "mm/s",
        "mm s-1",
    ):

        factor = 86400.0

    # Convert daily precipitation accumulations in m
    elif unit in (
        "m",
        "m/day",
        "m d-1",
        "m day-1",
    ):

        factor = 1000.0

    # Daily precipitation already expressed in mm
    elif unit in (
        "mm",
        "mm/day",
        "mm/d",
        "mm day-1",
        "mm d-1",
        "kg m-2",
    ):

        factor = 1.0

    else:

        raise ValueError(
            f"Unknown precipitation units: {unit!r}"
        )

    p = (
        p * float(factor)
    ).astype("float32").load()

    return p, unit


def longest(mask):
    """
    Calculate the maximum number of consecutive days satisfying
    a condition at each grid cell within one calendar year.
    """

    # Initialise current and maximum run lengths:
    run = np.zeros(
        mask.shape[1:],
        dtype=np.int16,
    )

    best = run.copy()

    # Update the run length for each day
    for day in mask.values:

        run = np.where(
            day,
            run + 1,
            0,
        )

        best = np.maximum(
            best,
            run,
        )

    # Preserve spatial coordinates
    return mask.isel(
        time=0,
        drop=True,
    ).copy(data=best)


def calculate(p, legacy=False):
    """
    Calculate annual precipitation indices and baseline
    wet-day percentile thresholds at each grid cell.
    """

    # Baseline wet-day percentile thresholds:
   

    base = p.isel(
        time=p.time.dt.year.isin(
            range(1981, 2011)
        )
    )

    # Select wet days with precipitation >= 1 mm
    wet_base = base.where(
        base >= 1.0
    )

    # Calculate dataset-specific percentile thresholds
    q = wet_base.quantile(
        [0.95, 0.99],
        dim="time",
        method="linear",
        skipna=True,
    ).astype("float32")

    thresholds = {
        k: q.isel(
            quantile=i,
            drop=True,
        )
        for i, k in enumerate((95, 99))
    }

    
    # Five-day precipitation accumulation
   

    # Calculate rolling accumulations before grouping by year
    # Each window is assigned to its final day
    rolling = p.rolling(
        time=5,
        min_periods=5,
    ).sum()

   
    # Annual precipitation indices
   

    annual = []

    for year, a in p.groupby("time.year"):

        # Identify wet days
        wet = a >= 1.0

        # Calculate annual maxima, spell lengths and intensity
        maps = {

            # Maximum one-day precipitation
            "Rx1day": a.max("time"),

            # Maximum consecutive five-day precipitation
            "Rx5day": rolling.sel(
                time=a.time
            ).max("time"),

            # Maximum consecutive dry days
            "CDD": longest(
                a < 1.0
            ),

            # Maximum consecutive wet day
            "CWD": longest(
                wet
            ),

            # Simple daily intensity index
            "SDII": a.where(
                wet
            ).mean("time"),
        }

      
        # Absolute precipitation threshold indices
     

        for k in (5, 10, 20, 50):

            maps[f"R{k}mm"] = (
                a >= k
            ).sum("time")

       
        # Percentile-based precipitation indices
      

        for k, threshold in thresholds.items():

            # Accumulate precipitation above the baseline
            # wet-day percentile threshold.
            total = a.where(
                a > threshold
            ).sum(
                "time",
                skipna=True,
            )

            if legacy:

                maps[f"R{k}p"] = total

            else:

                # Preserve missing values where the baseline
                # percentile threshold is undefined
                maps[f"R{k}p"] = total.where(
                    np.isfinite(threshold)
                )

        # Combine annual index maps
        block = xr.Dataset(maps)

        if not legacy:

            # Mask grid cells with no valid precip
            # (observations during the selected year)
            block = block.where(
                np.isfinite(a).any("time")
            )

        annual.append(
            block.expand_dims(
                year=[int(year)]
            )
        )

    # Combine all years.
    out = xr.concat(
        annual,
        dim="year",
    )

   
    # Assign index metadata and data types
    

    for name in list(out.data_vars):

        count = (
            name in ("CDD", "CWD")
            or name.endswith("mm")
        )

        out[name] = out[name].astype(
            "int16"
            if count and legacy
            else "float32"
        )

        if count:

            units = "days"

        elif name == "SDII":

            units = "mm/day"

        else:

            units = "mm"

        out[name].attrs = {
            "units": units,
        }

    
    # Include percentile thresholds and validity masks
    

    for k, threshold in thresholds.items():

        out[f"p{k}_wetday"] = threshold

        out[f"p{k}_wetday"].attrs = {
            "units": "mm/day",
        }

        out[f"valid{k}"] = np.isfinite(
            threshold
        ).astype("int8")

    # Record processing info
    out.attrs.update(
        analysis_period="1980-2014",
        baseline_period="1981-2010",
        wet_day_threshold_mm=1.0,
        calendar_used=p.time.dt.calendar,
        missing_policy=(
            "original"
            if legacy
            else "mask empty years and undefined thresholds"
        ),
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
        help="Daily precipitation NetCDF file(s)",
    )

    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory",
    )

    parser.add_argument(
        "--var",
        help="Input precipitation variable name",
    )

    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Retain the original missing-data behaviour",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files",
    )

    args = parser.parse_args()

    # Create the out dir
    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    jobs = {}

    # Remove duplicate input paths
    for path in dict.fromkeys(
        p.resolve() for p in args.inputs
    ):

        # Identify the CMIP6 model and ensemble member
        match = re.match(
            r"^(.+?)_(r\d+i\d+p\d+f\d+)(?:_|$)",
            path.stem,
        )

        if match:

            model, member = match.groups()

        elif path.stem.upper().startswith("ERA5"):

            model = "ERA5"
            member = ""

        else:

            parser.error(
                f"Expected ERA5 or MODEL_MEMBER prefix "
                f"in {path.name}"
            )

        # Construct the out filename
        prefix = (
            f"{model}_{member}"
            if member
            else model
        )

        dest = args.out / (
            f"{prefix}_ETCCDI_precip_indices_"
            "annual_maps_1980_2014_baseline_1981_2010.nc"
        )

        # Prevent duplicate outputs
        if (
            dest in jobs
            or (
                dest.exists()
                and not args.overwrite
            )
        ):

            parser.error(
                f"Output conflict for {dest.name}"
            )

        jobs[dest] = path, model, member

    
    # Process each dataset independently
   

    for dest, (path, model, member) in jobs.items():

        print(
            f"Processing {path.name}",
            flush=True,
        )

        # Load and standardise precip data
        with xr.open_dataset(path) as ds:

            p, unit = prepare(
                ds,
                args.var,
            )

        # Calculate annual precip indices
        out = calculate(
            p,
            args.legacy,
        )

        # Record source information without personal paths
        out.attrs.update(
            source_file=path.name,
            model=model,
            member=member,
            input_units=unit,
        )

        # Apply netcfd compression
        encoding = {
            v: {
                "zlib": True,
                "complevel": 4,
            }
            for v in out.data_vars
        }

        # Save after netcfd is fully written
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