import os
import csv
import re
from glob import glob

output_csv = "labels.csv"

# 1. Header with 19 landmarks (38 coordinates)
header = ["image_path"]
for i in range(1, 20):
    header.extend([f"L{i}_x", f"L{i}_y"])

def parse_txt_file(txt_path):
    """Extracts 19 (x, y) coordinates from a landmark text file."""
    coords_list = []
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # Find all integer or float numbers on the line
            numbers = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", line.strip())
            if len(numbers) >= 2:
                coords_list.extend([float(numbers[0]), float(numbers[1])])
            if len(coords_list) == 38: # Got all 19 pairs
                break
    return coords_list

def main():
    print("🔍 Scanning directory for images and annotation files...")
    
    # Recursively find all .bmp images
    all_bmp_files = glob("**/*.bmp", recursive=True)
    # Recursively find all .txt files
    all_txt_files = glob("**/*.txt", recursive=True)
    
    # Filter annotations to prefer 'senior' if available
    senior_txt_files = [f for f in all_txt_files if "senior" in f.lower()]
    candidate_txt_files = senior_txt_files if senior_txt_files else all_txt_files

    # Map file number (e.g. '001') -> file path
    image_map = {}
    for img_p in all_bmp_files:
        basename = os.path.splitext(os.path.basename(img_p))[0]
        # Match digits in name (e.g., '001', '150')
        match = re.search(r"\d+", basename)
        if match:
            key = f"{int(match.group()):03d}"
            image_map[key] = img_p

    annotation_map = {}
    for txt_p in candidate_txt_files:
        basename = os.path.splitext(os.path.basename(txt_p))[0]
        match = re.search(r"\d+", basename)
        if match:
            key = f"{int(match.group()):03d}"
            # Prioritize senior doctor annotations
            if key not in annotation_map or "senior" in txt_p.lower():
                annotation_map[key] = txt_p

    print(f" Found {len(image_map)} images and {len(annotation_map)} annotation files.")

    # Write to CSV
    matched_count = 0
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for i in range(1, 401):
            key = f"{i:03d}"
            if key in image_map and key in annotation_map:
                img_path = image_map[key]
                coords = parse_txt_file(annotation_map[key])
                
                if len(coords) == 38:
                    writer.writerow([img_path] + coords)
                    matched_count += 1

    print(f" SUCCESS: Wrote {matched_count} patient records to '{output_csv}'!")

if __name__ == "__main__":
    main()