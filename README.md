# Process-based evaluation of CMIP6 climate models for Europe

This repository contains the code and processed data accompanying the manuscript:

**Sensitivity of process-based climate model evaluation to internal variability: a CMIP6 assessment for Europe**

Mercer, G. et al. (in preparation).

The framework evaluates historical climate simulations from 40 CMIP6 models over the period 1980–2014. It assesses model performance across five diagnostic families and investigates the sensitivity of individual evaluation metrics and composite model rankings to internal climate variability.

## Overview

The evaluation comprises five diagnostic families.

| Diagnostic family | Evaluated quantities | Reference dataset |
|---|---|---|
| Jet dynamics | North Atlantic eddy-driven jet latitude, mass, tilt and variability | ERA5 |
| Jet–surface coupling | Regression patterns linking jet properties to European temperature and precipitation | ERA5 |
| Subpolar North Atlantic SST | Regional sea-surface temperature and its relationship with European summer temperature | ORAS5 and ERA5 |
| Temperature extremes | ETCCDI temperature indices | ERA5 |
| Precipitation extremes | ETCCDI precipitation indices | ERA5 |

Sensitivity to internal variability is assessed using three historical initial-condition large ensembles:

- MPI-ESM1-2-LR
- UKESM1-0-LL
- CanESM5

Candidate metrics are screened for sensitivity to internal variability and redundancy before aggregation into equally weighted diagnostic families. Additional experiments assess the sensitivity of model rankings to metric selection and ensemble-member choice.

Full methodological details are provided in the accompanying manuscript and supplementary material.

## Repository structure

```text
.
├── data/                 Processed datasets and evaluation metrics
├── preprocessing/        Data preparation and regridding
├── diagnostics/          Calculation of climate diagnostics
├── metrics/              Calculation of model evaluation metrics
├── evaluation/           Model evaluation and figure generation
│   └── results.ipynb     Reproduction of manuscript figures
├── figures/              Generated manuscript figures
├── results/              Model rankings and sensitivity statistics
├── environment.yml       Python software environment
├── LICENSE
└── README.md
```

## Installation

The required Python dependencies are specified in `environment.yml`.

Clone the repository and create the software environment using Conda.

```bash
git clone https://github.com/lomlom2012/cmip6-process-based-evaluation.git

cd cmip6-process-based-evaluation

conda env create -f environment.yml

conda activate cmip6-evaluation
```

Launch JupyterLab using:

```bash
jupyter lab
```

Additional dependencies for the jet diagnostics are described below.

## Reproducing the manuscript figures

The processed data required to reproduce the manuscript figures are provided in the `data/` directory. The original CMIP6 and reanalysis datasets are therefore unnecessary for figure reproduction.

Open and execute:

```text
evaluation/results.ipynb
```

The notebook is organised in manuscript order and uses relative paths. It should be executed with `evaluation/` as the working directory.

Generated figures are saved to `figures/`, and numerical ranking and sensitivity results are saved to `results/`.

| Figure | Description |
|---|---|
| Figure 1 | Subpolar North Atlantic and central European index domains |
| Figure 2 | Comparison of North Atlantic jet diagnostics |
| Figure 3 | Sensitivity of jet evaluation metrics to internal variability |
| Figure 4 | Jet–surface coupling regression maps |
| Figure 5 | Sensitivity of SST and European temperature metrics to internal variability |
| Figure 6 | Sensitivity of temperature and precipitation extreme metrics to internal variability |
| Figure 7 | Cross-model correlations between ETCCDI evaluation metrics |
| Figure 8 | Individual metric, diagnostic family and overall model rankings |
| Figure 9 | Sensitivity of model rankings to ensemble-member choice |
| Figure S1 | Sensitivity of model rankings to metric selection |

The notebook can be executed independently of the preprocessing, diagnostic and metric calculation scripts.

Cartopy may download Natural Earth map features automatically on first use.

## Reproducing the full evaluation

The full evaluation workflow is organised into four stages.

### 1. Preprocessing

The scripts in `preprocessing/` prepare the climate model and reanalysis data for diagnostic calculation, including regridding to a common 2° × 2° horizontal grid where required.

The original data extraction was performed using internal Met Office data-access tools. These tools are not distributed with this repository. Equivalent input datasets can be obtained from the public archives listed below.

Input and output paths should be configured according to the local data storage structure.

### 2. Diagnostic calculation

The scripts in `diagnostics/` calculate the climate diagnostics used throughout the evaluation, including:

- North Atlantic jet latitude and speed following Woollings et al. (2010).
- Object-based eddy-driven jet diagnostics following Pérez et al. (2024).
- Jet–surface regression maps.
- Subpolar North Atlantic sea-surface temperature indices.
- Temperature and precipitation extreme indices.

### 3. Evaluation metrics

The notebooks and scripts in `metrics/` quantify model errors relative to the corresponding reanalysis datasets.

Metrics include:

- Mean and standard deviation biases.
- Kolmogorov–Smirnov distances.
- Gaussian mixture model parameters.
- Spatial mean-squared errors.
- Regional mean-state biases.
- SST–temperature coupling metrics.

Metric calculations are performed separately for the CMIP6 multi-model ensemble and the individual large ensembles.

### 4. Metric selection and model evaluation

The evaluation notebook uses the processed metric datasets to:

1. Compare within-model and multi-model interquartile ranges.
2. Assess cross-model correlations between candidate metrics.
3. Aggregate retained metrics into diagnostic family scores.
4. Calculate overall model scores and rankings.
5. Assess ranking sensitivity to metric selection and ensemble-member replacement.

Metric errors are standardised across the included CMIP6 models using Z-scores. Scores are averaged within diagnostic families, and available families receive equal weight in the overall evaluation.

Lower error scores indicate better model performance. Rank 1 corresponds to the best-performing model.

## Data availability

### CMIP6

Historical CMIP6 simulations are available through the Earth System Grid Federation (ESGF).

- [ESGF CMIP6 data search](https://esgf-node.llnl.gov/search/cmip6/)

The evaluation uses the following climate variables.

| Variable | Description | Temporal resolution |
|---|---|---|
| `ua` | Eastward wind at 700 and 850 hPa | Daily |
| `tas` | Near-surface air temperature | Daily |
| `tasmax` | Daily maximum near-surface air temperature | Daily |
| `tasmin` | Daily minimum near-surface air temperature | Daily |
| `pr` | Precipitation | Daily |
| `tos` | Sea-surface temperature | Monthly |
| `areacello` | Ocean grid-cell area | Fixed |

The model and ensemble-member selection is documented in the accompanying manuscript and supplementary material.

### ERA5

ERA5 reanalysis data are available from the Copernicus Climate Change Service (C3S) Climate Data Store.

- [ERA5 pressure-level data](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels)
- [ERA5 single-level data](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels)

### ORAS5

ORAS5 ocean reanalysis data are available from the Copernicus Climate Change Service Climate Data Store.

- [ORAS5 global ocean reanalysis](https://cds.climate.copernicus.eu/datasets/reanalysis-oras5)

### Processed data

The `data/` directory contains the processed datasets required for figure reproduction, including:

- Jet diagnostic time series.
- Jet–surface regression maps.
- Regional sea-surface temperature data.
- CMIP6 and large-ensemble evaluation metric tables.

The full original climate model and reanalysis datasets are not included because of their size. Users should consult the original data providers for access conditions and licensing information.

## External software

### Woollings jet diagnostic

The Woollings et al. (2010) jet diagnostic is calculated using the `jsmetrics` Python package.

- [jsmetrics documentation](https://jsmetrics.readthedocs.io/)

### Object-based jet diagnostic

The object-based eddy-driven jet diagnostic uses the implementation accompanying Pérez et al. (2024).

- [Original implementation](INSERT_REPOSITORY_URL)

The external implementation should be obtained separately when reproducing the object-based jet diagnostics.

### Regridding

Horizontal regridding is performed using `xESMF`.

- [xESMF documentation](https://xesmf.readthedocs.io/)

## Citation

If you use this repository, please cite the accompanying manuscript and the archived version of the software.

### Manuscript

Mercer, G. et al. Sensitivity of process-based climate model evaluation to internal variability: a CMIP6 assessment for Europe. *Geoscientific Model Development*, submitted.

### Software

Mercer, G. (2026). Process-based evaluation of CMIP6 climate models for Europe (v1.0.0). Zenodo.

DOI: `INSERT_ZENODO_DOI`

## Acknowledgements

We acknowledge the World Climate Research Programme, which coordinated and promoted CMIP6, and thank the climate modelling groups for producing and making available their model output. We also acknowledge the Earth System Grid Federation for providing access to CMIP6 data.

We acknowledge the Copernicus Climate Change Service and the European Centre for Medium-Range Weather Forecasts for providing ERA5 and ORAS5 reanalysis data.

## Licence

The source code is distributed under the licence specified in the [LICENSE](LICENSE) file.

Third-party software and datasets remain subject to their respective licences and terms of use.

## Contact

Georgie Mercer  
University of Exeter  
Met Office

For questions regarding the implementation or reproducibility of the analysis, please open an issue on this repository.
