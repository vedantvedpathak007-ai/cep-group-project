import os
import shutil
from sklearn.model_selection import train_test_split
import glob
from tqdm import tqdm

def prepare_yolo_split(raw_images_dir, raw_labels_dir, output_dir, train_size=0.7, val_size=0.15, test_size=0.15, random_state=42):
    """Splits raw images and labels into train, val, test for YOLO training."""
    assert abs(train_size + val_size + test_size - 1.0) < 1e-9
    
    image_extensions = ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG')
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(raw_images_dir, ext)))
        
    print(f"Found {len(image_paths)} images")
    
    valid_pairs = []
    for img_path in image_paths:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(raw_labels_dir, f"{base_name}.txt")
        if os.path.exists(label_path):
            valid_pairs.append((img_path, label_path))
            
    print(f"Paired {len(valid_pairs)} images with labels")
    
    train_val_pairs, test_pairs = train_test_split(valid_pairs, test_size=test_size, random_state=random_state)
    relative_val_size = val_size / (train_size + val_size)
    train_pairs, val_pairs = train_test_split(train_val_pairs, test_size=relative_val_size, random_state=random_state)
    
    splits = {'train': train_pairs, 'val': val_pairs, 'test': test_pairs}
    
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'labels'), exist_ok=True)
        
    for split, pairs in splits.items():
        print(f"Copying {len(pairs)} files to {split}")
        for img_path, label_path in tqdm(pairs):
            img_dest = os.path.join(output_dir, split, 'images', os.path.basename(img_path))
            label_dest = os.path.join(output_dir, split, 'labels', os.path.basename(label_path))
            shutil.copy2(img_path, img_dest)
            shutil.copy2(label_path, label_dest)
            
    print("Dataset split complete!")
