"""
prepare_merged_dataset.py
--------------------------
Merges two dog detection datasets into a single YOLO-format dataset:
  1. Detection Dogs (Roboflow COCO JSON) — 212 images, 415 dog boxes
  2. Oxford-IIIT Pet (Pascal VOC XML)    — 2,498 dog images

Output structure written to:
    dog-tracking/datasets/merged-dogs/
        images/train/  (~2168 images)
        images/val/    (~543  images)
        labels/train/
        labels/val/
        merged-dogs.yaml

Run on host (not Docker):
    python prepare_merged_dataset.py
"""

import json
import os
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path

# ─── Config ───────────────────────────────────────────────────────────────────
DETECTION_DOGS_DIR  = r"C:\Users\sundr\Vaibhav\Coding\dog_behaviour_detector\data\train-detection-dogs"
OXFORD_IMG_DIR      = r"C:\Users\sundr\Vaibhav\Coding\dog_behaviour_detector\data\raw\oxford-pet\images"
OXFORD_XML_DIR      = r"C:\Users\sundr\Vaibhav\Coding\dog_behaviour_detector\data\raw\oxford-pet\annotations\xmls"
OUT_DIR             = r"C:\Users\sundr\Vaibhav\Coding\dog-tracking\datasets\merged-dogs"
VAL_RATIO           = 0.20
SEED                = 42
# ──────────────────────────────────────────────────────────────────────────────

random.seed(SEED)

def ensure_dirs():
    for split in ["train", "val"]:
        Path(OUT_DIR, "images", split).mkdir(parents=True, exist_ok=True)
        Path(OUT_DIR, "labels", split).mkdir(parents=True, exist_ok=True)

def copy_and_write(img_src, label_lines, split, stem):
    """Copy image and write YOLO label file to the correct split folder."""
    ext = Path(img_src).suffix
    dst_img = Path(OUT_DIR, "images", split, stem + ext)
    dst_lbl = Path(OUT_DIR, "labels", split, stem + ".txt")
    if Path(img_src).exists():
        shutil.copy2(img_src, dst_img)
        with open(dst_lbl, "w") as f:
            f.write("\n".join(label_lines))
        return True
    return False

# ─── Source 1: Detection Dogs (COCO JSON) ────────────────────────────────────
def load_detection_dogs():
    annot_path = Path(DETECTION_DOGS_DIR, "_annotations.coco.json")
    with open(annot_path) as f:
        coco = json.load(f)

    img_lookup = {img["id"]: img for img in coco["images"]}
    # Only Dog class (category_id=1)
    dog_anns = [a for a in coco["annotations"] if a["category_id"] == 1]

    anns_per_img = {}
    for a in dog_anns:
        anns_per_img.setdefault(a["image_id"], []).append(a)

    entries = []
    for img_id, anns in anns_per_img.items():
        info = img_lookup[img_id]
        W, H = info["width"], info["height"]
        img_path = Path(DETECTION_DOGS_DIR, info["file_name"])
        lines = []
        for ann in anns:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            cx = (x + w/2) / W
            cy = (y + h/2) / H
            nw, nh = w/W, h/H
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        entries.append((str(img_path), lines, f"dd_{img_id}"))
    print(f"  Detection Dogs: {len(entries)} images loaded")
    return entries

# ─── Source 2: Oxford-IIIT Pet (Pascal VOC XML, dogs only) ───────────────────
def load_oxford_dogs():
    entries = []
    xml_files = list(Path(OXFORD_XML_DIR).glob("*.xml"))
    skipped = 0

    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except ET.ParseError:
            continue

        dog_lines = []
        sz = root.find("size")
        if sz is None:
            continue

        W_el = sz.find("width")
        H_el = sz.find("height")
        if W_el is None or H_el is None or not W_el.text or not H_el.text:
            continue
        W, H = int(W_el.text), int(H_el.text)
        if W <= 0 or H <= 0:
            continue

        for obj in root.findall("object"):
            name_el = obj.find("name")
            if name_el is None or name_el.text != "dog":
                continue
            bb = obj.find("bndbox")
            if bb is None:
                continue
            try:
                xmin = float(bb.find("xmin").text)
                ymin = float(bb.find("ymin").text)
                xmax = float(bb.find("xmax").text)
                ymax = float(bb.find("ymax").text)
            except (TypeError, AttributeError):
                continue

            # Clamp to image bounds
            xmin = max(0, min(xmin, W))
            ymin = max(0, min(ymin, H))
            xmax = max(0, min(xmax, W))
            ymax = max(0, min(ymax, H))

            bw = xmax - xmin
            bh = ymax - ymin
            if bw <= 0 or bh <= 0:
                continue

            cx = (xmin + bw/2) / W
            cy = (ymin + bh/2) / H
            nw, nh = bw/W, bh/H
            dog_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        if not dog_lines:
            skipped += 1
            continue

        fname = root.find("filename")
        if fname is None or not fname.text:
            fname_str = xml_path.stem + ".jpg"
        else:
            fname_str = fname.text
            if not Path(fname_str).suffix:
                fname_str += ".jpg"

        img_path = Path(OXFORD_IMG_DIR, fname_str)
        stem = f"oxford_{xml_path.stem}"
        entries.append((str(img_path), dog_lines, stem))

    print(f"  Oxford-IIIT Pet: {len(entries)} dog images loaded  ({skipped} skipped — no dog objects)")
    return entries

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  Preparing Merged Dog Detection Dataset")
    print("="*60)

    ensure_dirs()

    # Load both sources
    dd_entries = load_detection_dogs()
    ox_entries = load_oxford_dogs()

    all_entries = dd_entries + ox_entries
    print(f"\n  Total combined entries: {len(all_entries)}")

    # Shuffle and split 80/20
    random.shuffle(all_entries)
    split_idx   = int(len(all_entries) * (1 - VAL_RATIO))
    train_set   = all_entries[:split_idx]
    val_set     = all_entries[split_idx:]
    print(f"  Train: {len(train_set)}  |  Val: {len(val_set)}")

    # Write splits
    ok_train = sum(copy_and_write(img, lbl, "train", stem) for img, lbl, stem in train_set)
    ok_val   = sum(copy_and_write(img, lbl, "val",   stem) for img, lbl, stem in val_set)
    print(f"  Written — Train: {ok_train}  |  Val: {ok_val}")
    print(f"  Skipped (missing images): {len(train_set)-ok_train + len(val_set)-ok_val}")

    # Write YAML
    yaml_path = Path(OUT_DIR, "merged-dogs.yaml")
    yaml_content = (
        "# Merged Dog Detection Dataset (Docker paths)\n"
        "path: /app/datasets/merged-dogs\n"
        "train: images/train\n"
        "val:   images/val\n\n"
        "nc: 1\n"
        "names: ['Dog']\n"
    )
    yaml_path.write_text(yaml_content)
    print(f"\n  YAML written to: {yaml_path}")
    print("  Dataset preparation complete!\n")

if __name__ == "__main__":
    main()
