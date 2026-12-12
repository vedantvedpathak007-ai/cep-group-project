import json, os
from pycocotools.coco import COCO

ANN_FILE = r'C:\Users\LOQ\Desktop\Claude code\data\taco\annotations\instances_plastic.json'
coco_gt = COCO(ANN_FILE)

print("First 5 images from COCO:")
for i, (img_id, img_info) in enumerate(list(coco_gt.imgs.items())[:5]):
    print(f"  ID {img_id}: file_name = {repr(img_info['file_name'])}")

IMG_DIR = r'C:\Users\LOQ\Desktop\Claude code\data\taco\images\val'
print(f"\nIMG_DIR = {IMG_DIR}")
img_files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
print(f"First 5 files in IMG_DIR: {img_files[:5]}")

# Build mapping
file_to_info = {}
for img_id, img_info in coco_gt.imgs.items():
    file_name = img_info['file_name']
    # Normalize backslashes to forward slashes
    file_name = file_name.replace('\\', '/')
    file_to_info[file_name] = {
        'id': img_id,
        'width': img_info['width'],
        'height': img_info['height']
    }

print(f"\nBuilt mapping with {len(file_to_info)} entries")
print("First 5 mapping keys:")
for k in list(file_to_info.keys())[:5]:
    print(f"  {repr(k)}")

print("\nChecking each val image:")
for fname in img_files[:5]:
    # Construct relative path from DATA_ROOT: images/val/xxxxxx
    rel_path = os.path.join("images", "val", fname).replace('\\', '/')
    print(f"fname: {fname}")
    print(f"rel_path: {repr(rel_path)}")
    print(f"In mapping? {rel_path in file_to_info}")
    if rel_path in file_to_info:
        print(f"  -> img_id: {file_to_info[rel_path]['id']}")
    else:
        print("  -> NOT FOUND")
        # Let's see what keys we have that contain the filename
        matches = [k for k in file_to_info.keys() if fname in k]
        print(f"  -> Keys containing fname: {matches[:3]}")