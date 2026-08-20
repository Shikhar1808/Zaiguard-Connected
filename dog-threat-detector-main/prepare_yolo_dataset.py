"""
prepare_yolo_dataset.py
-----------------------
Converts the Detection Dogs COCO JSON dataset into YOLO format
with an 80/20 train/val split, and writes a data.yaml config file.

Only the 'Dog' class (category_id=1) is used for training.

Output structure:
    dog-tracking/
    └── datasets/
        └── detection-dogs/
            ├── images/
            │   ├── train/   (169 images)
            │   └── val/     (43 images)
            ├── labels/
            │   ├── train/   (169 .txt files)
            │   └── val/     (43 .txt files)
            └── detection-dogs.yaml
"""

import json
import os
import shutil
import random
from pathlib import Path

# ─── Config ───────────────────────────────────────────────────────────────────
ANNOT_FILE   = r"C:\Users\sundr\Vaibhav\Coding\dog_behaviour_detector\data\train-detection-dogs\_annotations.coco.json"
SRC_IMG_DIR  = r"C:\Users\sundr\Vaibhav\Coding\dog_behaviour_detector\data\train-detection-dogs"
OUT_DIR      = r"C:\Users\sundr\Vaibhav\Coding\dog-tracking\datasets\detection-dogs"
DOG_CAT_ID   = 1     # COCO category_id for 'Dog'
VAL_RATIO    = 0.20
SEED         = 42
# ──────────────────────────────────────────────────────────────────────────────

def main():
    random.seed(SEED)

    with open(ANNOT_FILE) as f:
        coco = json.load(f)

    # Build lookups
    img_lookup   = {img["id"]: img for img in coco["images"]}
    dog_anns     = [a for a in coco["annotations"] if a["category_id"] == DOG_CAT_ID]

    # Group dog annotations by image_id
    anns_per_img = {}
    for a in dog_anns:
        anns_per_img.setdefault(a["image_id"], []).append(a)

    # Only include images that have at least one dog annotation
    img_ids_with_dogs = sorted(anns_per_img.keys())
    print(f"Images with dog annotations: {len(img_ids_with_dogs)}")

    # 80/20 split
    random.shuffle(img_ids_with_dogs)
    split_idx  = int(len(img_ids_with_dogs) * (1 - VAL_RATIO))
    train_ids  = img_ids_with_dogs[:split_idx]
    val_ids    = img_ids_with_dogs[split_idx:]
    print(f"Train: {len(train_ids)}  |  Val: {len(val_ids)}")

    # Create output directories
    for split in ["train", "val"]:
        Path(OUT_DIR, "images", split).mkdir(parents=True, exist_ok=True)
        Path(OUT_DIR, "labels", split).mkdir(parents=True, exist_ok=True)

    def write_split(ids, split_name):
        for img_id in ids:
            img_info = img_lookup[img_id]
            fname    = img_info["file_name"]
            W, H     = img_info["width"], img_info["height"]

            # Copy image
            src = os.path.join(SRC_IMG_DIR, fname)
            dst = os.path.join(OUT_DIR, "images", split_name, fname)
            if os.path.exists(src):
                shutil.copy2(src, dst)
            else:
                print(f"  [WARN] Missing image: {fname}")
                continue

            # Write YOLO label file
            stem      = Path(fname).stem
            lbl_path  = os.path.join(OUT_DIR, "labels", split_name, stem + ".txt")
            lines     = []
            for ann in anns_per_img.get(img_id, []):
                x, y, w, h = [float(v) for v in ann["bbox"]]
                cx = (x + w / 2) / W
                cy = (y + h / 2) / H
                nw = w / W
                nh = h / H
                # class 0 = dog (only one class in our YOLO dataset)
                lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            with open(lbl_path, "w") as f:
                f.write("\n".join(lines))

        print(f"  [{split_name}] wrote {len(ids)} images + labels")

    write_split(train_ids, "train")
    write_split(val_ids,   "val")

    # Write data.yaml
    yaml_path = os.path.join(OUT_DIR, "detection-dogs.yaml")
    yaml_content = f"""# Detection Dogs — YOLO format
path: {OUT_DIR.replace(chr(92), '/')}
train: images/train
val:   images/val

nc: 1
names: ['Dog']
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"\nDataset YAML written to: {yaml_path}")
    print("Dataset preparation complete!")


if __name__ == "__main__":
    main()
