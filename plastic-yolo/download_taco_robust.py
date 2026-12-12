'''
Robust downloader for TACO images.
Handles connection errors, invalid images, and allows resuming.
'''
import os
import sys
import time
import json
import requests
from PIL import Image
from io import BytesIO

def download_image(url, filepath, retries=3, backoff_factor=0.5):
    """Download a single image with retry logic."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                      '(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()  # will raise HTTPError for bad responses
            # quick check: content-type should be image
            ct = resp.headers.get('content-type', '')
            if not ct.startswith('image/'):
                # Some servers return HTML error pages with 200; we'll still try to open
                pass
            img_data = resp.content
            # Verify it's a valid image
            img = Image.open(BytesIO(img_data))
            img.verify()  # verify integrity
            # If verification passed, write file
            with open(filepath, 'wb') as f:
                f.write(img_data)
            return True
        except (requests.exceptions.RequestException,
                OSError,  # includes PIL.UnidentifiedImageError, IOError
                Image.UnidentifiedImageError) as e:
            # Log and retry
            if attempt < retries - 1:
                wait = backoff_factor * (2 ** attempt)
                time.sleep(wait)
                continue
            else:
                print(f"\n[ERROR] Failed after {retries} attempts: {url}")
                print(f"        Reason: {e}")
                return False
        except Exception as e:
            print(f"\n[ERROR] Unexpected error: {e}")
            return False
    return False

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Download TACO images robustly')
    parser.add_argument('--dataset_path', required=False, default='TACO-master/data/annotations.json',
                        help='Path to annotations JSON')
    args = parser.parse_args()

    dataset_dir = os.path.dirname(args.dataset_path)
    images_dir = os.path.join(dataset_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)

    print(f'Loading annotations from {args.dataset_path}...')
    with open(args.dataset_path, 'r') as f:
        coco = json.load(f)

    images = coco['images']
    total = len(images)
    print(f'Found {total} images to process.')

    success = 0
    fail = 0
    skipped = 0

    for idx, img_info in enumerate(images):
        file_name = img_info['file_name']
        url_original = img_info.get('flickr_url')
        url_resized = img_info.get('flickr_640_url')
        # Prefer original; fallback to resized
        url = url_original if url_original else url_resized
        if not url:
            print(f"\n[WARN] No URL for image {file_name}")
            fail += 1
            continue

        file_path = os.path.join(images_dir, file_name)
        # Ensure subdirectories exist
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        # If file already exists, try to verify it
        if os.path.isfile(file_path):
            try:
                with open(file_path, 'rb') as f:
                    img = Image.open(f)
                    img.verify()
                # If we get here, file is good
                skipped += 1
                # Update progress
                if (idx + 1) % 50 == 0 or idx == total - 1:
                    print(f'\rProcessed {idx+1}/{total} | OK: {success} | Skip: {skipped} | Fail: {fail}', end='')
                continue
            except Exception:
                # Corrupted or incomplete file – we'll re-download
                pass

        # Download
        if download_image(url, file_path):
            success += 1
        else:
            fail += 1

        # Progress update every 20 images or at the end
        if (idx + 1) % 20 == 0 or idx == total - 1:
            print(f'\rProcessed {idx+1}/{total} | OK: {success} | Skip: {skipped} | Fail: {fail}', end='')

    print('\n' + '='*60)
    print(f'Download complete.')
    print(f'  Successfully downloaded: {success}')
    print(f'  Skipped (already valid): {skipped}')
    print(f'  Failed: {fail}')
    print(f'  Total processed: {total}')

if __name__ == '__main__':
    main()