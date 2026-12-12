import json
from pycocotools.coco import COCO

gt_file = r'C:\Users\LOQ\Desktop\Claude code\data\taco\annotations\instances_plastic.json'
pred_file = r'C:\Users\LOQ\Desktop\Claude code\data\taco\annotations\yolo_test_predictions.json'

print('Loading GT...')
coco_gt = COCO(gt_file)
print('GT: {} images, {} annotations'.format(len(coco_gt.imgs), len(coco_gt.anns)))

print('Loading predictions...')
with open(pred_file, 'r') as f:
    pred_data = json.load(f)

print('Pred keys:', list(pred_data.keys()))
print('Number of images in pred:', len(pred_data['images']))
print('Number of annotations in pred:', len(pred_data['annotations']))
print('First few images:')
for i, im in enumerate(pred_data['images'][:3]):
    print(f'  {im}')
print('First few annotations:')
for i, ann in enumerate(pred_data['annotations'][:3]):
    print(f'  {ann}')

# Now try to loadRes
print('\\nTrying loadRes...')
try:
    coco_dt = coco_gt.loadRes(pred_file)
    print('Success! DT: {} annotations'.format(len(coco_dt.anns)))
except Exception as e:
    print('Failed:', e)
    # Let's see what the internal structure looks like after json load but before loadRes?
    # Maybe the issue is that the IDs are not integers? Let's check types.
    print('\\nChecking types of first annotation:')
    first = pred_data['annotations'][0]
    for k, v in first.items():
        print(f'  {k}: {type(v)} = {v}')
    # Check image IDs in pred images
    print('\\nChecking types of first image:')
    first_im = pred_data['images'][0]
    for k, v in first_im.items():
        print(f'  {k}: {type(v)} = {v}')
    # Check that all annotation IDs are unique?
    ann_ids = [ann['id'] for ann in pred_data['annotations']]
    print(f'\\nNumber of annotation IDs: {len(ann_ids)}, unique: {len(set(ann_ids))}')
    # Check that all image IDs in annotations refer to existing images in pred images
    pred_image_ids = {im['id'] for im in pred_data['images']}
    missing = [ann['image_id'] for ann in pred_data['annotations'] if ann['image_id'] not in pred_image_ids]
    print(f'Number of annotations with missing image_id: {len(missing)}')
    if missing:
        print('Example missing image_id:', missing[0])
    # Check categories
    print('\\nCategories:', pred_data['categories'])