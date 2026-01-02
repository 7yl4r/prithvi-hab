Searches OBIS for HAB blooms, fetches satellite images from Copernicus, and cuts patches for prithvi tuning.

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