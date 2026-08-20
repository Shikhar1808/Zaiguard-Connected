import os
import cv2
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path

# Config
DATASETS_DIR = Path(r"c:\Users\sundr\Vaibhav\Coding\dog-tracking\datasets")
OUT_DIR = DATASETS_DIR / "merged-dogs"
VAL_RATIO = 0.20
SEED = 42
random.seed(SEED)

def parse_cvat_xml(xml_path, seq_id):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    boxes_by_frame = {}
    
    for track in root.findall("track"):
        label = track.get("label", "").lower()
        if label != "dog":
            continue
            
        for box in track.findall("box"):
            frame = int(box.get("frame"))
            xtl = float(box.get("xtl"))
            ytl = float(box.get("ytl"))
            xbr = float(box.get("xbr"))
            ybr = float(box.get("ybr"))
            
            # Clamp to prevent negatives just in case
            xtl = max(0, xtl)
            ytl = max(0, ytl)
            
            boxes_by_frame.setdefault(frame, []).append((xtl, ytl, xbr, ybr))
            
    return boxes_by_frame

def main():
    print("Extracting Kaggle Dataset and merging into merged-dogs...")
    
    entries = []
    
    # Kaggle dataset was extracted to datasets/1, datasets/2, datasets/3
    for seq_id in ["1", "2", "3"]:
        seq_dir = DATASETS_DIR / seq_id
        xml_path = seq_dir / "annotations.xml"
        if not xml_path.exists():
            print(f"Skipping {seq_id}, no annotations.xml")
            continue
            
        boxes_by_frame = parse_cvat_xml(xml_path, seq_id)
        
        # Read the csv or just format the string
        # Convention: 1_frame_00.png, 1_frame_01.png etc.
        for frame, boxes in boxes_by_frame.items():
            img_name = f"{seq_id}_frame_{frame:02d}.png"
            img_path = seq_dir / "images" / img_name
            
            if not img_path.exists():
                print(f"Warning: {img_path} not found")
                continue
                
            entries.append((img_path, boxes, f"kaggle_{seq_id}_f{frame:02d}"))
            
    print(f"Found {len(entries)} annotated frames in Kaggle dataset.")
    
    # Shuffle and split
    random.shuffle(entries)
    split_idx = int(len(entries) * (1 - VAL_RATIO))
    train_set = entries[:split_idx]
    val_set = entries[split_idx:]
    
    print(f"Adding {len(train_set)} to train, {len(val_set)} to val")
    
    def process_split(split_entries, split_name):
        copied = 0
        for img_path, boxes, stem in split_entries:
            # Get dimensions
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            
            yolo_lines = []
            for (xtl, ytl, xbr, ybr) in boxes:
                bw = xbr - xtl
                bh = ybr - ytl
                cx = (xtl + bw / 2) / w
                cy = (ytl + bh / 2) / h
                nw = bw / w
                nh = bh / h
                # Constrain to 0-1
                cx = max(0, min(cx, 1))
                cy = max(0, min(cy, 1))
                nw = max(0, min(nw, 1))
                nh = max(0, min(nh, 1))
                yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                
            if not yolo_lines:
                continue
                
            dst_img = OUT_DIR / "images" / split_name / (stem + img_path.suffix)
            dst_lbl = OUT_DIR / "labels" / split_name / (stem + ".txt")
            
            shutil.copy2(img_path, dst_img)
            dst_lbl.write_text("\n".join(yolo_lines))
            copied += 1
            
        return copied

    ok_train = process_split(train_set, "train")
    ok_val = process_split(val_set, "val")
    
    print(f"Successfully merged {ok_train} train images and {ok_val} val images.")

if __name__ == "__main__":
    main()
