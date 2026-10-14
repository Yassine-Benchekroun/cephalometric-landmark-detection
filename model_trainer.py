import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader, random_split, Subset
import sys

# Import your custom Dataset class from data_processor.py
from data_processor import CephalometricDataset 

train_transforms = T.Compose([
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
])

def build_model():
    """
    Builds an EfficientNet-B4 backbone with a custom regression head outputting
    38 coordinates in [0.0, 1.0]  (19 cephalometric landmarks × x/y).

    EfficientNet-B4 specs:
      - Input resolution : 380×380 (default), accepts 512×512 via Global Avg Pool
      - Parameters       : ~19.3 M
      - ImageNet Top-1   : 83.4 %
      - Feature vector   : 1792-dim (after Global Avg Pool)
    """
    model = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT)

    # EfficientNet's classifier is: Sequential(Dropout, Linear(1792, 1000))
    # We grab in_features from the existing Linear layer (index 1)
    in_features = model.classifier[1].in_features  # 1792

    # Replace with our custom regression head
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 38),
        nn.Sigmoid()          # Outputs normalized [0.0, 1.0]
    )

    return model


def print_landmark_metrics(model, val_loader, device, thresholds=[0.01, 0.02, 0.04]):
    """
    Standard Cephalometric Localization Metrics (replaces the Confusion Matrix).

    A confusion matrix is invalid for coordinate regression because all 19
    landmarks are always present in the ground truth — there are no true
    "Negative" samples, so TN and FP are always 0.  The medical imaging
    community uses MRE + SDR instead (ISBI 2015 clinical standard).

    Metrics reported:
      - MRE  (Mean Radial Error)       : average Euclidean distance (normalized).
      - SDR  (Successful Detection Rate): % of landmarks within each threshold
                                          (~5 px / ~10 px / ~20 px on 512x512).
    """
    model.eval()
    all_dists = []

    with torch.no_grad():
        for images, targets in val_loader:
            images  = images.to(device)
            targets = targets.to(device)
            outputs = model(images)

            # Reshape to (Batch, 19 landmarks, 2 coordinates)
            outputs_pairs = outputs.view(-1, 19, 2)
            targets_pairs = targets.view(-1, 19, 2)

            # Euclidean distance per landmark
            radial_dist = torch.sqrt(torch.sum((outputs_pairs - targets_pairs) ** 2, dim=-1))
            all_dists.append(radial_dist.cpu().numpy().flatten())

    all_dists     = np.concatenate(all_dists)
    total_landmarks = len(all_dists)

    print("\n" + "=" * 60)
    print("CEPHALOMETRIC LANDMARK LOCALIZATION EVALUATION")
    print("=" * 60)
    print(f"Total Landmarks Evaluated                    : {total_landmarks}")
    print(f"Mean Radial Error  — MRE  (normalized [0,1]) : {np.mean(all_dists):.4f}")
    print(f"Median Radial Error       (normalized [0,1]) : {np.median(all_dists):.4f}")
    print("-" * 60)
    print("Successful Detection Rate (SDR):")
    for th in thresholds:
        success = (all_dists <= th).sum()
        rate    = (success / total_landmarks) * 100.0
        print(f"  Threshold <= {th:.2f}  (~{int(th * 512):>3d} px) :  {rate:6.2f}%  ({success}/{total_landmarks})")
    print("=" * 60 + "\n")


def train_model(model, train_loader, val_loader, weights_dir, num_epochs=100, lr=1e-3, save_path="model_weights.pth", device="cpu"):
    """
    Training function using MSELoss and Adam optimizer.
    Tracks training & validation loss history and logs MRE + SDR per epoch.

    Metrics logged:
      - Train / Val MSE Loss  : regression objective (valid).
      - MRE (Mean Radial Error): mean Euclidean distance between predicted and
                                  ground-truth landmark coordinates (normalized).
      - SDR @0.02             : % of predictions within ~10 px (ISBI 2015 standard).
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.to(device)

    # Initialize two empty lists before the training loop starts
    train_loss_history = []
    val_loss_history = []

    train_samples = len(train_loader.dataset)
    val_samples = len(val_loader.dataset)

    best_sdr = 0.0

    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train()
        running_train_loss = 0.0
        running_mre = 0.0   # Mean Radial Error accumulator
        running_sdr = 0.0   # Successful Detection Rate accumulator

        for images, targets in train_loader:
            images  = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_train_loss += loss.item() * batch_size

            with torch.no_grad():
                # Reshape to (Batch, 19 landmarks, 2 coordinates)
                outputs_pairs = outputs.view(-1, 19, 2)
                targets_pairs = targets.view(-1, 19, 2)

                # Euclidean distance per landmark
                radial_dist = torch.sqrt(torch.sum((outputs_pairs - targets_pairs) ** 2, dim=-1))

                # MRE — Mean Radial Error (lower is better)
                mre = radial_dist.mean().item()
                running_mre += mre * batch_size

                # SDR @0.02 — % of landmarks within ~10 px on 512x512 (higher is better)
                sdr = (radial_dist <= 0.02).float().mean().item() * 100.0
                running_sdr += sdr * batch_size

        epoch_train_loss = running_train_loss / train_samples if train_samples > 0 else 0.0
        epoch_mre        = running_mre        / train_samples if train_samples > 0 else 0.0
        epoch_sdr        = running_sdr        / train_samples if train_samples > 0 else 0.0

        # --- Validation Phase ---
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                outputs = model(images)
                loss = criterion(outputs, targets)
                running_val_loss += loss.item() * images.size(0)

        epoch_val_loss = running_val_loss / val_samples if val_samples > 0 else 0.0

        # Append final values to the lists at the end of every epoch
        train_loss_history.append(epoch_train_loss)
        val_loss_history.append(epoch_val_loss)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] | "
            f"Train Loss: {epoch_train_loss:.7f} | "
            f"Val Loss: {epoch_val_loss:.7f} | "
            f"Gap: {abs(epoch_val_loss - epoch_train_loss):.7f} | "
            f"MRE: {epoch_mre:.4f} | "
            f"SDR @0.02: {epoch_sdr:.2f}%"
        )

        # --- SAVE WEIGHTS PER EPOCH ---
        import os
        os.makedirs(weights_dir, exist_ok=True)
        if epoch_sdr > best_sdr:
            best_sdr = epoch_sdr
            epoch_save_path = os.path.join(weights_dir, f"epoch_{epoch + 1}.pth")
            torch.save(model.state_dict(), epoch_save_path)
            print(f"  --> New best SDR achieved! Weights saved.")

    torch.save(model.state_dict(), save_path)
    print(f"Model saved successfully to {save_path}")

    return train_loss_history, val_loss_history


if __name__ == "__main__":

    # =========================================================================
    #  ▼▼▼  CHANGE THIS ONE LINE TO SWITCH BETWEEN THE TWO MODES  ▼▼▼
    #
    # here the condition is >= 2 instead of ==2 because we will run this training 
    # program on google collab and i would like to save the weights of each epoch so i add the path of the saved wheights files 
    # in the 3rd argument so the length of sys.argv will be 3
    if len(sys.argv) >= 3: 
        MODE = sys.argv[1]          # value passed from terminal
        WEIGHTS_DIR = sys.argv[2]   # Catch the weights directory from Colab
    else:
        MODE = "overfit"            # default — safe fallback if no argument given
        WEIGHTS_DIR = "weights_attempts"
    assert MODE in ("overfit", "train"), f"Unknown MODE: '{MODE}'. Use 'overfit' or 'train'."

    # 1. Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining initialized on device : {device}")
    print(f"Mode                           : {MODE.upper()}\n")

    # 2. Model (pretrained EfficientNet-B4 backbone + custom regression head)
    model = build_model()

    # 3. Load full dataset (augmentation disabled in both modes for now)
    full_dataset = CephalometricDataset(csv_file="labels.csv", transform=None)
    print(f"Full dataset size : {len(full_dataset)} images")

    # -------------------------------------------------------------------------
    # MODE 1 — OVERFIT SANITY CHECK
    # Use exactly 4 images for BOTH train and val (same images intentionally).
    # Goal : prove the model can memorize → if both losses → ~0, the model
    #        has enough capacity and the data pipeline is correct.
    # Expected output : Train Loss and Val Loss both dropping to near 0.
    # -------------------------------------------------------------------------
    if MODE == "overfit":
        OVERFIT_INDICES = [0, 1, 2, 3]           # 4 fixed images
        overfit_dataset = Subset(full_dataset, OVERFIT_INDICES)

        train_loader = DataLoader(overfit_dataset, batch_size=4, shuffle=False)
        val_loader   = DataLoader(overfit_dataset, batch_size=4, shuffle=False)

        num_epochs = 200
        save_path  = "model_weights_overfit.pth"

        print(f"Images used      : {len(overfit_dataset)} (indices {OVERFIT_INDICES})")
        print("Train / Val      : SAME 4 images (intentional — forcing overfit)")
        print("Data augmentation: DISABLED")
        print(f"Epochs           : {num_epochs}")
        print(f"Save path        : {save_path}\n")
        print("Expected: Both Train Loss and Val Loss should drop toward ~0.0")
        print("─" * 70)

    # -------------------------------------------------------------------------
    # MODE 2 — REAL TRAINING (full dataset, proper 80/20 split)
    # Train and Val use DIFFERENT images.
    # Goal : model learns to generalize to unseen X-rays.
    # Expected output : both losses drop, Gap stays small (< 0.005).
    #                   If Val Loss rises while Train Loss drops → overfitting.
    # -------------------------------------------------------------------------
    elif MODE == "train": 
        # --- 1. Set this to True to enable, or False to disable ---
        USE_AUGMENTATION = True 

        chosen_transform = train_transforms if USE_AUGMENTATION else None
        # 1. Create TWO datasets: one for training (augmented), one for val (clean)
        dataset_for_train = CephalometricDataset(csv_file="labels.csv", transform=chosen_transform)
        dataset_for_val   = CephalometricDataset(csv_file="labels.csv", transform=None)

        total      = len(full_dataset)
        train_size = int(0.8 * total)             # 80 % for training
        val_size   = total - train_size            # 20 % for validation

        # 2. Generate reproducible random indices for the split
        indices = torch.randperm(total, generator=torch.Generator().manual_seed(42)).tolist()
        train_indices = indices[:train_size]
        val_indices   = indices[train_size:]

        # 3. Create Subsets using the correct dataset versions
        train_dataset = Subset(dataset_for_train, train_indices)
        val_dataset   = Subset(dataset_for_val, val_indices)

        # num_workers=2 forces Colab's 2 CPU cores to process augmented images in parallel.
        # pin_memory=True speeds up the transfer of those images from CPU RAM to GPU VRAM.
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2, pin_memory=True)
        val_loader   = DataLoader(val_dataset,   batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

        aug_status = "ENABLED (Photometric only)" if USE_AUGMENTATION else "DISABLED"

        num_epochs = 100
        save_path  = "model_weights.pth"

        print(f"Train images     : {len(train_dataset)}  ({train_size}/{total}  = 80%)")
        print(f"Val   images     : {len(val_dataset)}   ({val_size}/{total}  = 20%)")
        print("Train / Val      : DIFFERENT images (proper generalization test)")
        print(f"Data augmentation: {aug_status}")
        print(f"Epochs           : {num_epochs}")
        print(f"Save path        : {save_path}\n")
        print("Expected: Train Loss drops. Val Loss should follow closely (small Gap).")
        print("If Gap grows large → overfitting. Stop early or add regularization.")
        print("─" * 70)

    # 4. Training loop (shared by both modes)
    train_loss_history, val_loss_history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        weights_dir=WEIGHTS_DIR,
        num_epochs=num_epochs,
        lr=1e-3,
        save_path=save_path,
        device=device
    )

    # 5. Landmark localization metrics (MRE + SDR)
    print_landmark_metrics(model, val_loader, device, thresholds=[0.01, 0.02, 0.04])

    # 6. Loss curve plot
    print("Plotting loss curves...")
    plt.figure(figsize=(10, 6))
    epoch_range = range(1, num_epochs + 1)

    train_label = "Train Loss (4 imgs)"  if MODE == "overfit" else "Train Loss (80%)"
    val_label   = "Val Loss (same imgs)" if MODE == "overfit" else "Val Loss (20%)"
    title       = ("Overfit Sanity Check — Train & Val Loss (Same 4 Images)"
                   if MODE == "overfit" else
                   "Real Training — Train vs Val Loss (80/20 Split)")

    plt.plot(epoch_range, train_loss_history, label=train_label, color="#1f77b4", linewidth=2)
    plt.plot(epoch_range, val_loss_history,   label=val_label,   color="#ff7f0e", linewidth=2, linestyle="--")
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("MSE Loss", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    plot_filename = f"loss_curve_{MODE}.png"
    plt.savefig(plot_filename, dpi=300)
    print(f"Loss curve saved as '{plot_filename}'")
    plt.show()