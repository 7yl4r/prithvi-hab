"""
Download occurrence records of Karenia brevis from OBIS, identify "bloom conditions", and save to CSV.
"""

TID = 233015  # taxon ID for Karenia brevis
AREA_BBOX = [-88.0, 24.0, -79.0, 31.0]  # lat/lon box around Florida

"""
## "bloom conditions"
Defined records with individualCount > 10000 cells/L.

Scientific and monitoring frameworks generally agree:
* < 1e3 cells L⁻¹ — background presence (not a bloom)
* 1e3–5e3 cells L⁻¹ — initiation/low-level bloom
* ≥ 5e3 cells L⁻¹ — actionable bloom (e.g., shellfish closure)
* ≥ 1e5 cells L⁻¹ — moderate bloom with clear ecological/health impacts
* ≥ 1e6 cells L⁻¹ — dense, highly impactful bloom event

### References for bloom definitions
Molecular Detection and Quantitation of the Red Tide Dinoflagellate Karenia brevis in the Marine Environment. PMC.
https://pmc.ncbi.nlm.nih.gov/articles/PMC194946
  * < 1,000 cells L⁻¹  background presence
  * > 5,000 cells L⁻¹ shellfish closure
  * > 10⁶ cells L⁻¹ dense bloom impacts 


U.S. National Shellfish Sanitation Program guideline.
https://www.mdpi.com/2077-1312/7/2/24/htm
* recommends 5,000 cells L⁻¹ as a regulatory threshold for management action. 

Assessment of the sub-lethal impacts of Karenia brevis on hard clams.
https://www.sciencedirect.com/science/article/pii/S156898832500023X

* ~1,000 cells L⁻¹ typical background
* defines ecological bloom conditions starting at thousands to millions of cells L⁻¹. 
"""
BLOOM_THRESHOLD_CELLS_PER_L = 1e6

# use pyOBIS to download records of `Karenia brevis` with Extended Measurement or Facts (eMoFs) 
import pyobis
import pandas as pd

geom = f"POLYGON(({AREA_BBOX[0]} {AREA_BBOX[1]},{AREA_BBOX[2]} {AREA_BBOX[1]},{AREA_BBOX[2]} {AREA_BBOX[3]},{AREA_BBOX[0]} {AREA_BBOX[3]},{AREA_BBOX[0]} {AREA_BBOX[1]}))"
query = pyobis.occurrences.search(
    taxonid=TID, 
    geometry=geom,
    # size=10,  # TODO: rm after done testing
    # hasextensions="MeasurementOrFact"
)
query.execute()

df = query.to_pandas()

# === filter by individualCount to identify blooms
# print count of each df['organismQuantityType'] to identify most common types
print(df['organismQuantityType'].value_counts())

# convert df['organismQuantity'] to numeric, coerce errors to NaN
df['organismQuantity'] = pd.to_numeric(df['organismQuantity'], errors='coerce')

# select organismQUantityType == 'cells/L' or 'cells per litre' and individualCount > threshold
bloom_df = df[
    (df['organismQuantityType'].isin([
        'cells/L', 
        'cells per litre'
    ])) & 
    (df['organismQuantity'] > BLOOM_THRESHOLD_CELLS_PER_L)
]

# === save results to CSV
OUTPUT_CSV = "kbrevis_bloom_records_obis.csv"
bloom_df.to_csv(OUTPUT_CSV, index=False)