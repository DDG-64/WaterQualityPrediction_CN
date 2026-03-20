# Water Quality Prediction

> **This is a shared, collaboratively developed codebase.** All contributors are welcome to use, modify, and extend the code for research purposes.

An end-to-end machine learning system for predicting surface water quality across China's national monitoring stations. The project integrates multi-source remote sensing data (ERA5 climate reanalysis, CAMS atmospheric composition, Dynamic World land cover, and LandScan population density) from Google Earth Engine with ground-truth water quality observations and socioeconomic indicators from the China Statistical Yearbook. It provides a complete pipeline — from automated data acquisition and multi-step feature engineering to GPU-accelerated model training — culminating in a hierarchical multi-modality quantile regression model that produces probabilistic forecasts at both 3-day (4-hour resolution) and 14-day (daily resolution) horizons for 9 water quality targets.

## Project Structure

```
WaterQualityPrediction/
├── config/
│   ├── settings.py                        # GEE initialization & shared utilities
│   └── pipeline_config_example.yaml       # Example config for download & processing runners
├── data_download/
│   ├── run_download.py                    # Unified download runner (config-driven)
│   ├── download_cams.py                   # CAMS atmospheric composition data
│   ├── download_era5.py                   # ERA5-Land climate reanalysis data
│   ├── download_dw.py                     # Dynamic World land use classification
│   └── download_population.py             # LandScan population density data
├── data_processing/
│   ├── run_pipeline.py                    # Unified processing runner (config-driven)
│   ├── step0_merge_era5.py                # Merge ERA5 time periods
│   ├── step1_era5_features.py             # ERA5 precipitation features + 4h downsample
│   ├── step2_cams_encoding.py             # Fix CAMS CSV encoding to UTF-8
│   ├── step3_cams_align.py                # Align CAMS to 4-hour intervals
│   ├── step4_utc_to_local.py              # UTC to local time conversion
│   ├── step5_landuse_aggregate.py         # Aggregate Dynamic World land use
│   ├── step6_merge_all.py                 # Merge WQ + ERA5 + CAMS + land use
│   ├── step7_clean_combine.py             # Clean NaN rows and combine
│   ├── assign_climate_zone.py              # Assign Koppen climate zone via shapefile spatial join
│   ├── step8_add_population.py            # Add LandScan population + climate zone
│   ├── step9_statistical_yearbook.py      # Add China Statistical Yearbook indicators
│   └── landuse_image_fusion.py            # GPU-accelerated land use image fusion
├── samples/
│   ├── raw/                               # Raw water quality monitoring data (3 stations)
│   ├── processed/                         # Final processed output (65 columns, 3 stations)
│   ├── sample_population_climate/         # Population & climate zone per station (for step 8)
│   ├── sample_stations_cams.xlsx          # Station list for CAMS download
│   └── sample_data_interpolated.xlsx      # China Statistical Yearbook (for step 9)
├── data_splitting/
│   ├── utils.py                           # Shared splitting utilities (loading, normalization, GPU windowing)
│   ├── split_4h.py                        # 3-day prediction split (4h resolution, 19 steps)
│   └── split_1day.py                      # 14-day prediction split (daily resolution, 15 steps)
├── models/
│   ├── model.py                           # Hierarchical 4-modality quantile regression model
│   ├── losses.py                          # Quantile loss & masked MSE loss
│   └── metrics.py                         # NSE, RMSE, MAE evaluation metrics
├── training/
│   ├── dataset.py                         # Dataset loading & DataLoader construction
│   ├── train.py                           # Training with configurable horizons & quantiles
│   └── evaluate.py                        # Evaluation with station-level analysis & visualization
├── data/
│   └── climate_map/                       # Koppen climate zone shapefile (气候区划.shp)
├── pretrained/
│   ├── 3day/                              # 3-day (4h) pretrained weights (9 targets, ~54MB each)
│   └── 14day/                             # 14-day (daily) pretrained weights (9 targets, ~54MB each)
├── .env.example                           # GEE project ID template
├── requirements.txt                       # Python dependencies
└── .gitignore
```

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/WaterQualityPrediction.git
cd WaterQualityPrediction

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Configure GEE credentials
cp .env.example .env
# Edit .env and set GEE_PROJECT_ID=your-gee-project-id
```

## Setup

1. **Google Earth Engine**: You need an active [GEE account](https://earthengine.google.com/). On first run, the scripts will trigger `ee.Authenticate()` if needed.

2. **Environment variable**: Set `GEE_PROJECT_ID` in your `.env` file or pass `--gee-project-id` to each script.

3. **GPU (optional)**: The land use image fusion pipeline (`landuse_image_fusion.py`) uses PyTorch with CUDA for GPU-accelerated processing. It falls back to CPU if no GPU is available.

## Usage

### Quick Start (Config-Driven)

All download and processing steps can be run via a single YAML config file:

```bash
# 1. Copy and edit the config template
cp config/pipeline_config_example.yaml config/pipeline_config.yaml
# Edit config/pipeline_config.yaml with your paths

# 2. Run all GEE data downloads
python data_download/run_download.py --config config/pipeline_config.yaml --steps all

# 3. Run all processing steps
python data_processing/run_pipeline.py --config config/pipeline_config.yaml --steps all
```

### Download Data (Selective)

```bash
# Run specific downloads only
python data_download/run_download.py --config config/pipeline_config.yaml --steps cams,era5
python data_download/run_download.py --config config/pipeline_config.yaml --steps population

# List available downloads
python data_download/run_download.py --list
```

Or run individual scripts directly:

```bash
python data_download/download_cams.py \
  --input-file samples/sample_stations_cams.xlsx \
  --output-dir output/cams \
  --start-date 2022-01-01 --end-date 2022-02-01

python data_download/download_era5.py \
  --input-file data/station_list.csv --output-dir output/era5

python data_download/download_dw.py \
  --input-file data/station_list.csv --output-file output/land_use.csv

python data_download/download_population.py \
  --input-folder data/station_csvs --output-folder output/population
```

### Data Processing Pipeline (Selective)

```bash
# Run all steps sequentially
python data_processing/run_pipeline.py --config config/pipeline_config.yaml --steps all

# Run a range of steps
python data_processing/run_pipeline.py --config config/pipeline_config.yaml --steps 0-3

# Run specific steps
python data_processing/run_pipeline.py --config config/pipeline_config.yaml --steps 6,7,8,9

# Run by name
python data_processing/run_pipeline.py --config config/pipeline_config.yaml --steps climate,add_population

# List all steps
python data_processing/run_pipeline.py --list
```

Or run individual scripts directly. The full pipeline:

```
ERA5 (hourly)                CAMS (raw)                    Dynamic World
     │                            │                              │
     ▼                            ▼                              ▼
Step 0: merge_era5           Step 2: cams_encoding         landuse_image_fusion
(merge time periods)         (fix CSV encoding)            (GPU image fusion)
     │                            │                              │
     ▼                            ▼                              ▼
Step 1: era5_features        Step 3: cams_align            Step 5: landuse_aggregate
(precip features + 4h)       (align to 4h intervals)       (monthly proportions)
     │                            │                              │
     ▼                            ▼                              │
Step 4: utc_to_local ◄───── Step 4: utc_to_local                │
(UTC → UTC+8)                                                    │
     │                            │                              │
     └────────────────┬───────────┘──────────────────────────────┘
                      ▼
              Step 6: merge_all
              (join WQ + ERA5 + CAMS + land use)
                      │
                      ▼
              Step 7: clean_combine
              (drop NaN, compute stats)
                      │
                      ▼
              Step 8: add_population                  Population/Climate
              (LandScan + Koppen climate zone)  ◄──── (per-station CSVs)
                      │
                      ▼
              Step 9: statistical_yearbook            data_interpolated.xlsx
              (GDP, population, water use)  ◄──────── (China Statistical Yearbook)
                      │
                      ▼
              Final Dataset (65 columns)
```

```bash
# Step 0: Merge ERA5 download batches
python data_processing/step0_merge_era5.py \
  --folder1 output/era5_batch1 --folder2 output/era5_batch2 \
  --output-folder output/era5_merged

# Step 1: ERA5 feature engineering (requires cupy for GPU, falls back to numpy)
python data_processing/step1_era5_features.py \
  --input-folder output/era5_merged --output-folder output/era5_p0

# Step 2: Fix CAMS CSV encoding
python data_processing/step2_cams_encoding.py \
  --input-folder output/cams --output-folder output/cams_utf8

# Step 3: Align CAMS to 4-hour intervals
python data_processing/step3_cams_align.py \
  --input-folder output/cams_utf8 --output-folder output/cams_aligned

# Step 4: UTC to local time (processes both ERA5 and CAMS)
python data_processing/step4_utc_to_local.py \
  --folders output/era5_p0:output/era5_local output/cams_aligned:output/cams_local

# Step 5: Aggregate Dynamic World land use
python data_processing/step5_landuse_aggregate.py \
  --input-file output/land_use.csv --output-file output/landuse_monthly.xlsx

# Step 6: Main merge (water quality + ERA5 + CAMS + land use)
python data_processing/step6_merge_all.py \
  --wq-folder data/water_quality \
  --era5-folder output/era5_local \
  --cams-folder output/cams_local \
  --landuse-file output/landuse_monthly.xlsx \
  --output-folder output/merged

# Step 7: Clean and combine
python data_processing/step7_clean_combine.py \
  --input-folder output/merged --output-folder output/cleaned

# Assign Koppen climate zone (uses shapefile spatial join)
python data_processing/assign_climate_zone.py \
  --input-folder output/population_raw \
  --output-folder output/population_climate

# Step 8: Add LandScan population and Koppen climate zone
python data_processing/step8_add_population.py \
  --input-folder output/cleaned \
  --population-folder output/population_climate \
  --output-folder output/with_population

# Step 9: Add China Statistical Yearbook indicators (final step)
python data_processing/step9_statistical_yearbook.py \
  --input-folder output/with_population \
  --yearbook-file data/data_interpolated.xlsx \
  --output-folder output/final_dataset
```

### Land Use Image Fusion Pipeline

The fusion pipeline has four subcommands:

```bash
# Part A: GPU-accelerated monthly image fusion
python data_processing/landuse_image_fusion.py fuse \
  --input-parent data/raw_images \
  --output-parent data/fused_images \
  --csv-root data/csv_output

# Part B: Generate CSV from processed PNG images
python data_processing/landuse_image_fusion.py to-csv \
  --input-parent data/fused_images \
  --csv-output data/csv_output

# Part C: Downsample images via majority vote
python data_processing/landuse_image_fusion.py downsample \
  --input-root data/fused_images \
  --output-root data/downsampled \
  --target-size 32 32

# Part D: Merge CSV files into XLSX
python data_processing/landuse_image_fusion.py merge \
  --csv-folder data/csv_output \
  --output-xlsx data/merged_output.xlsx
```

### Data Splitting

Split the final dataset into train/val/test sets with GPU-accelerated sliding window extraction:

```bash
# 3-day prediction at 4-hour resolution (seq_len=12, 19 steps)
python -m data_splitting.split_4h \
  --input-folder output/final_dataset \
  --output-folder output/split_4h

# 14-day prediction at daily resolution (seq_len=1, 15 steps)
python -m data_splitting.split_1day \
  --input-folder output/final_dataset \
  --output-folder output/split_1day
```

### Model Training

Train the hierarchical 4-modality quantile regression model. Supports configurable prediction horizons and quantile levels:

```bash
# 3-day prediction with default quantiles [0.1, 0.5, 0.9]
python -m training.train \
  --data-dir output/split_4h \
  --prediction-length 19 --seq-len 12 \
  --quantiles 0.1 0.5 0.9

# 14-day prediction with custom 5-quantile levels
python -m training.train \
  --data-dir output/split_1day \
  --prediction-length 15 --seq-len 1 \
  --quantiles 0.05 0.25 0.5 0.75 0.95

# Train specific targets only (e.g., water temperature and pH)
python -m training.train \
  --data-dir output/split_4h \
  --prediction-length 19 --seq-len 12 \
  --target-indices 1 2
```

### Model Evaluation

Evaluate pretrained models with station-level analysis, prediction interval plots, and coverage metrics:

```bash
# 3-day evaluation
python -m training.evaluate \
  --data-dir output/split_4h \
  --prediction-length 19 --seq-len 12 \
  --quantiles 0.1 0.5 0.9 --step-label "4 hour"

# 14-day evaluation
python -m training.evaluate \
  --data-dir output/split_1day \
  --prediction-length 15 --seq-len 1 \
  --quantiles 0.1 0.5 0.9 --step-label "1 day"

# With province-level aggregation
python -m training.evaluate \
  --data-dir output/split_4h \
  --prediction-length 19 --seq-len 12 \
  --province-mapping data/province_mapping.xlsx
```

## Data Sources

| Dataset | GEE Collection | Description |
|---------|---------------|-------------|
| [CAMS NRT](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_CAMS_NRT) | `ECMWF/CAMS/NRT` | Atmospheric composition (aerosol, NO2, SO2, CO, CH4) |
| [ERA5-Land Hourly](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY) | `ECMWF/ERA5_LAND/HOURLY` | Climate reanalysis (temperature, precipitation, radiation) |
| [Dynamic World](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1) | `GOOGLE/DYNAMICWORLD/V1` | Near real-time land use/land cover classification |
| [LandScan](https://doi.org/10.48690/1527702) | `projects/sat-io/open-datasets/ORNL/LANDSCAN_GLOBAL` | Global population density |
| [China Statistical Yearbook](https://data.stats.gov.cn/) | N/A (offline Excel) | Regional GDP, population, water use indicators |

## Output Format

The final dataset (step 9 output) contains **65 columns** per station:

| Column Group | Columns | Source |
|---|---|---|
| Location & metadata (6) | province, basin, station, Date, city, river | Water quality monitoring |
| Water quality (13) | water class, temperature, pH, DO, conductivity, turbidity, CODMn, NH3-N, TP, TN, Chl-a, algae density, status | Water quality monitoring |
| Geolocation (3) | longitude, latitude, month | Coordinate matching |
| ERA5 climate (15) | LAI, snowfall, runoff, radiation, pressure, temperature, evaporation, precipitation (1d/7d/14d), no-rain duration | GEE ERA5-Land |
| CAMS air quality (7) | AOD, PM10, NO2, SO2, CO, NO, CH4 | GEE CAMS NRT |
| Land cover (9) | water, snow/ice, trees, grass, flooded vegetation, crops, shrub/scrub, built, bare | GEE Dynamic World |
| Population & climate (2) | LandScan population, Koppen climate code | GEE LandScan + Koppen |
| Socioeconomic (9) | year, GDP, GDP per capita, primary/secondary/tertiary industry, urban population, water use, water per capita | China Statistical Yearbook |

## Spatial Buffer

All download scripts use a **5km x 5km square buffer** around each station point for spatial aggregation, implemented via `ee.Geometry.Point().buffer().bounds()`.

## License

This project is for research purposes supporting academic publication.
