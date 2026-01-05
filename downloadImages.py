import pandas as pd
import requests
import os
from pathlib import Path
import time
from tqdm import tqdm
import getpass
import json
import stat

# =====================================================================
# === Configuration
# =====================================================================
OUTPUT_DIR = "/media/tylar/T7/sentinel2_images"  # Directory to save downloaded images
MAX_RETRIES = 3  # Number of retry attempts for failed downloads
RETRY_DELAY = 5  # Seconds to wait between retries
TIMEOUT = 300  # Request timeout in seconds (5 minutes)
CREDENTIALS_FILE = ".copernicus_credentials.json"  # Cached credentials file
SKIP_CLOUDY_IMAGES = True  # Skip downloading images above MAX_CLOUD_COVER
MAX_CLOUD_COVER_DOWNLOAD = 5.0  # Maximum cloud cover to download (if SKIP_CLOUDY_IMAGES=True)

# Copernicus Data Space Ecosystem authentication
# Sign up at: https://dataspace.copernicus.eu/
AUTH_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
# =====================================================================

def load_cached_credentials() -> tuple:
    """
    Load cached credentials from file if they exist.
    
    Returns:
    --------
    tuple : (username, password) or (None, None) if not found
    """
    if os.path.exists(CREDENTIALS_FILE):
        try:
            with open(CREDENTIALS_FILE, 'r') as f:
                creds = json.load(f)
                return creds.get('username'), creds.get('password')
        except Exception as e:
            print(f"Warning: Could not load cached credentials: {e}")
    return None, None

def save_credentials(username: str, password: str):
    """
    Save credentials to a secure file (readable only by owner).
    
    Parameters:
    -----------
    username : str
        Copernicus Data Space username
    password : str
        Copernicus Data Space password
    """
    try:
        creds = {
            'username': username,
            'password': password
        }
        
        # Write credentials to file
        with open(CREDENTIALS_FILE, 'w') as f:
            json.dump(creds, f)
        
        # Set file permissions to 600 (readable/writable by owner only)
        os.chmod(CREDENTIALS_FILE, stat.S_IRUSR | stat.S_IWUSR)
        
    except Exception as e:
        print(f"Warning: Could not save credentials: {e}")

def get_access_token(username: str, password: str) -> str:
    """
    Obtain an access token from Copernicus Data Space Ecosystem.
    
    Parameters:
    -----------
    username : str
        Copernicus Data Space username
    password : str
        Copernicus Data Space password
        
    Returns:
    --------
    str : Access token
    """
    data = {
        "client_id": "cdse-public",
        "username": username,
        "password": password,
        "grant_type": "password",
    }
    
    try:
        response = requests.post(AUTH_URL, data=data, timeout=30)
        response.raise_for_status()
        token_data = response.json()
        return token_data["access_token"]
    except Exception as e:
        print(f"✗ Authentication failed: {e}")
        return None

# Try to load cached credentials first
username, password = load_cached_credentials()

if username and password:
    print("=" * 60)
    print("Using cached credentials...")
    print(f"Username: {username}")
    print("=" * 60)
    print("\nAuthenticating...")
    access_token = get_access_token(username, password)
    
    if not access_token:
        print("✗ Cached credentials are invalid. Please re-enter.")
        username = None
        password = None

# Prompt for credentials if not cached or if cached credentials failed
if not username or not password or not access_token:
    print("=" * 60)
    print("Copernicus Data Space Ecosystem Authentication")
    print("Sign up at: https://dataspace.copernicus.eu/")
    print("=" * 60)
    username = input("Enter username: ").strip()
    password = getpass.getpass("Enter password: ")
    
    print("\nAuthenticating...")
    access_token = get_access_token(username, password)
    
    if not access_token:
        print("✗ Failed to obtain access token. Please check your credentials.")
        exit(1)
    
    # Save credentials for future use
    save_choice = input("\nSave credentials for future use? (y/n): ").strip().lower()
    if save_choice == 'y':
        save_credentials(username, password)
        print(f"✓ Credentials saved to {CREDENTIALS_FILE} (readable only by you)")

print("✓ Authentication successful!\n")

# Load df from csv
df = pd.read_csv("sentinel2_images_per_obis_record.csv")

# Filter to only records with valid download URLs
df = df[df['download_url'].notna()]

# Fix download URLs to use the correct endpoint
# The catalogue URL needs to be replaced with the zipper service URL
df['download_url'] = df['download_url'].str.replace(
    'https://catalogue.dataspace.copernicus.eu/odata/v1/Products',
    'https://zipper.dataspace.copernicus.eu/odata/v1/Products',
    regex=False
)

print(f"Found {len(df)} records with download URLs")
if SKIP_CLOUDY_IMAGES:
    print(f"Cloud filter: Skipping images with > {MAX_CLOUD_COVER_DOWNLOAD}% cloud cover")
else:
    print(f"Cloud filter: Disabled (will download all images)")
print(f"Images will be saved to: {OUTPUT_DIR}/\n")

# Create output directory if it doesn't exist
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

def download_image(url: str, output_path: str, access_token: str, max_retries: int = MAX_RETRIES) -> bool:
    """
    Download a Sentinel-3 image from the given URL.
    
    Parameters:
    -----------
    url : str
        Download URL for the image
    output_path : str
        Path where the image should be saved
    access_token : str
        Authentication token
    max_retries : int
        Maximum number of download attempts
        
    Returns:
    --------
    bool : True if download successful, False otherwise
    """
    headers = {"Authorization": f"Bearer {access_token}"}
    
    for attempt in range(max_retries):
        try:
            # Check if file already exists
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                if file_size > 0:
                    print(f"  ✓ Already exists ({file_size / (1024**2):.1f} MB), skipping...")
                    return True
            
            # Make the request with streaming to handle large files
            response = requests.get(url, headers=headers, stream=True, timeout=TIMEOUT)
            response.raise_for_status()
            
            # Get total file size if available
            total_size = int(response.headers.get('content-length', 0))
            
            # Download with progress bar
            with open(output_path, 'wb') as f:
                if total_size > 0:
                    with tqdm(total=total_size, unit='B', unit_scale=True, desc="  Downloading") as pbar:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                                pbar.update(len(chunk))
                else:
                    # No content-length header, download without progress bar
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            
            # Verify file was written
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                print(f"  ✓ Downloaded successfully ({os.path.getsize(output_path) / (1024**2):.1f} MB)")
                return True
            else:
                print(f"  ✗ Download failed: File is empty")
                if os.path.exists(output_path):
                    os.remove(output_path)
                    
        except requests.exceptions.RequestException as e:
            print(f"  ✗ Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                print(f"  Retrying in {RETRY_DELAY} seconds...")
                time.sleep(RETRY_DELAY)
            else:
                return False
                
        except Exception as e:
            print(f"  ✗ Unexpected error: {e}")
            return False
    
    return False

# Track download statistics
successful_downloads = 0
failed_downloads = 0
skipped_downloads = 0
skipped_cloudy = 0

# Track download metadata for CSV output
download_records = []

# Download each image
for idx, row in df.iterrows():
    record_id = row['record_id']
    image_name = row['best_match_name']
    download_url = row['download_url']
    observation_date = row['observation_date']
    observation_lat = row['observation_lat']
    observation_lon = row['observation_lon']
    cloud_cover = row.get('cloud_cover_percentage', 100.0)
    
    if pd.isna(download_url) or pd.isna(image_name):
        print(f"Record {record_id}: Missing URL or name, skipping...")
        skipped_downloads += 1
        continue
    
    # Check cloud cover filter
    if SKIP_CLOUDY_IMAGES and cloud_cover > MAX_CLOUD_COVER_DOWNLOAD:
        print(f"Record {record_id}: {image_name}")
        print(f"  ⊗ Skipping: {cloud_cover:.1f}% cloud cover (max: {MAX_CLOUD_COVER_DOWNLOAD}%)")
        skipped_cloudy += 1
        continue
    
    # Create output filename (use .zip extension as Sentinel-3 products are typically zipped)
    output_filename = f"{image_name}.zip"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    print(f"Record {record_id}: {image_name}")
    
    # Download the image
    success = download_image(download_url, output_path, access_token)
    
    if success:
        successful_downloads += 1
        # Add record to download metadata
        download_records.append({
            'observation_date': observation_date,
            'observation_lat': observation_lat,
            'observation_lon': observation_lon,
            'image_filename': output_filename
        })
    else:
        failed_downloads += 1
    
    # Small delay to be nice to the server
    time.sleep(1)
    print()

# Save download metadata to CSV
if download_records:
    downloads_df = pd.DataFrame(download_records)
    downloads_csv = "downloaded_images_metadata.csv"
    downloads_df.to_csv(downloads_csv, index=False)
    print(f"✓ Download metadata saved to {downloads_csv}\n")

# Print summary
print("=" * 60)
print("=== Download Summary ===")
print(f"Total records: {len(df)}")
print(f"Successful downloads: {successful_downloads}")
print(f"Failed downloads: {failed_downloads}")
print(f"Skipped (missing data): {skipped_downloads}")
if SKIP_CLOUDY_IMAGES:
    print(f"Skipped (too cloudy): {skipped_cloudy}")
print(f"\nImages saved to: {os.path.abspath(OUTPUT_DIR)}/")
if download_records:
    print(f"Metadata saved to: downloaded_images_metadata.csv")
print("=" * 60) 