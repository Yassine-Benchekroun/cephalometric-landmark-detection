import os
import csv
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class CephalometricDataset(Dataset):
    """
    PyTorch Dataset for loading Cephalometric X-ray images and normalizing landmark coordinates.
    """
    def __init__(self, csv_file="labels.csv", orig_width=1935.0, orig_height=2400.0, target_size=(512, 512), transform=None):
        self.csv_file = csv_file
        self.orig_width = float(orig_width)
        self.orig_height = float(orig_height)
        self.target_size = target_size
        self.transform = transform
        self.samples = []


        with open(self.csv_file, mode="r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)  # Skip header line
            for row in reader:
                if not row:
                    continue
                image_path = row[0]
                coords = [float(val) for val in row[1:39]]
                self.samples.append((image_path, coords))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, coords = self.samples[idx]

        # Load image in RGB
        image = Image.open(image_path).convert("RGB")

        # Resize image to target_size (512, 512)
        image = image.resize(self.target_size, Image.BILINEAR)

        # Convert image to float tensor (3, 512, 512) normalized to [0.0, 1.0]
        img_np = np.array(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(img_np).permute(2, 0, 1)

        # Apply photometric data augmentation ONLY to training samples
        if self.transform is not None:
            image_tensor = self.transform(image_tensor)

        # Normalize coordinates: x by orig_width (1935), y by orig_height (2400)
        norm_coords = []
        for i in range(len(coords)):
            if i % 2 == 0:  # x coordinate
                norm_coords.append(coords[i] / self.orig_width)
            else:  # y coordinate
                norm_coords.append(coords[i] / self.orig_height)

        target_tensor = torch.tensor(norm_coords, dtype=torch.float32)

        return image_tensor, target_tensor


if __name__ == "__main__":
    # Instantiate dataset and dataloader to verify standalone execution
    dataset = CephalometricDataset(csv_file="labels.csv")
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    for images, targets in dataloader:
        print(f"Image batch shape: {images.shape}")
        print(f"Target batch shape: {targets.shape}")
        break
