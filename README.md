Workflow for building NASA Prithvi-EO tuning patches from OBIS records and Copernicus Sentinel-2 images.

Searches OBIS for HAB blooms, fetches satellite images from Copernicus, and cuts tuning patches.

# Setup
Tested on Ubuntu 24.04 with Python 3.11.9.

```bash
pip install pandas requests rasterio tqdm
```

# Usage
```bash
python getOBISRecords.py
python getImagesNamesPerOBISRecord.py  # Searches for Sentinel-2 L2A images
python downloadImages.py
python cutTuningPatches.py  # Extracts 224x224 pixel patches (6.7km at 30m resolution)
```