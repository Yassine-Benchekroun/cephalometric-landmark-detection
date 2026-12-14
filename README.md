# 🩺 DentaVision AI: Automated Cephalometric Landmark Detection & Steiner Analysis

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Architecture](https://img.shields.io/badge/Backbone-EfficientNet--B4-green.svg)](#architecture-evolution)
[![Metric](https://img.shields.io/badge/Peak%20SDR-80.28%25-brightgreen.svg)](#model-performance--results)
[![Clinical Standard](https://img.shields.io/badge/Benchmark-ISBI%202015-orange.svg)](#evaluation-metrics)

> An end-to-end deep learning and computer vision framework for **automated cephalometric landmark localization (19 anatomical landmarks)**, **Steiner orthodontic analysis**, and **skeletal classification** with a real-time dark medical dashboard.

---

## 📌 Table of Contents
- [Clinical Motivation & Problem Statement](#-clinical-motivation--problem-statement)
- [Dataset & Confidentiality Challenges](#-dataset--confidentiality-challenges)
- [Architecture Evolution](#-architecture-evolution)
  - [Attempt 1: MobileNetV3-Small & Custom MLP Head](#attempt-1-mobilenetv3-small--custom-mlp-head)
  - [The Evaluation Metric Trap](#the-evaluation-metric-trap)
  - [The 4-Image Overfit Test & The Switch to EfficientNet-B4](#the-4-image-overfit-test--the-switch-to-efficientnet-b4)
- [Data Augmentation Strategy](#-data-augmentation-strategy)
  - [Geometric vs. Photometric Augmentation](#geometric-vs-photometric-augmentation)
  - [Offline vs. Online Augmentation](#offline-vs-online-augmentation)
- [Systems & Pipeline Engineering (4 Bottlenecks Solved)](#-systems--pipeline-engineering-4-bottlenecks-solved)
- [Under the Hood: Training Mechanics & Mathematics](#-under-the-hood-training-mechanics--mathematics)
- [Orthodontic Diagnostics: Steiner Analysis](#-orthodontic-diagnostics-steiner-analysis)
- [Project Structure](#-project-structure)
- [Installation & Quickstart](#-installation--quickstart)

---

## 🏥 Clinical Motivation & Problem Statement

In orthodontic treatment planning, **lateral cephalometric analysis** is the gold standard for diagnosing craniofacial deformities and malocclusions. Traditionally, orthodontists trace anatomical landmarks manually on radiographic X-rays—a tedious process subject to significant intra-observer and inter-observer variability.

### The Engineering Challenges:
1. **The Cold-Start Dilemma:** Training deep convolutional neural networks from scratch on high-resolution medical imagery requires tens of thousands of annotations and massive compute budgets.
   - **Solution:** Leverage **Transfer Learning & Fine-Tuning** on state-of-the-art vision backbones pretrained on ImageNet.
2. **Data Privacy Constraints:** Clinical patient datasets from practicing orthodontists are protected under strict medical confidentiality protocols.
   - **Solution:** Curated and standardized a structured open-source benchmark dataset of **400 high-resolution lateral cephalograms** from Kaggle (aligned with the ISBI 2015 Cephalometric Challenge).

---

## 🔬 Architecture Evolution

```
Raw X-Ray (512x512)
        │
        ▼
┌────────────────────────────────────────────────────────┐
│ Pretrained Backbone (EfficientNet-B4 Feature Extractor) │
│ Global Average Pooling ──► 1792 Feature Embeddings     │
└────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────────────────┐
│ Custom Dimensionality Reduction & Regression Head      │
│ Linear(1792 ──► 128) ──► ReLU ──► Dropout(p=0.20)      │
│ Linear(128 ──► 38)   ──► Sigmoid Activation            │
└────────────────────────────────────────────────────────┘
        │
        ▼
38 Normalized Coordinate Values [0.0, 1.0] (19 Landmark Pairs: x, y)
        │
        ▼
Cephalometric Steiner Math Engine (SNA, SNB, ANB & Skeletal Class I/II/III)
```

### Attempt 1: MobileNetV3-Small & Custom MLP Head
The initial exploration utilized **MobileNetV3-Small** due to its lightweight profile:
- **Base Model:** 1 input layer + 33 hidden layers (32 convolutional layers + 1 non-convolutional layer) + 1000-class classification head.
- **Custom Regression Head:** 
  - The standard 1000-class output was removed.
  - Following Adaptive Average Pooling, we extracted **576 feature representations**.
  - Direct compression from $576 \rightarrow 38$ risks catastrophic information loss. Therefore, a multi-stage **MLP regression head** was engineered:
    $$\text{Input: } 576 \longrightarrow \text{Hidden: } 128 \ (\text{with } 20\% \text{ Dropout}) \longrightarrow \text{Output: } 38 \ (19 \text{ landmarks} \times 2 \ [x, y] \text{ coordinates})$$
  - The **20% Dropout** prevented the dense layers from overfitting aggressively and altering the pretrained feature weights too rapidly.

### The Evaluation Metric Trap
Initial validation applied standard academic classification metrics (**Accuracy, Precision, F1-Score**), yielding dismal scores of only **30%–40%**. 

**Why Classification Metrics Failed:**
In coordinate regression, every image contains all 19 anatomical landmarks. There are no true negative background classes; a confusion matrix does not exist ($TN=0, FP=0$). 

The evaluation pipeline was revised to follow the **ISBI 2015 Clinical Standard**:
1. **MRE (Mean Radial Error):** Average normalized Euclidean distance between predicted and ground-truth coordinates:
   $$\text{MRE} = \frac{1}{N \cdot K} \sum_{i=1}^{N} \sum_{k=1}^{K} \sqrt{(x_k^{(i)} - \hat{x}_k^{(i)})^2 + (y_k^{(i)} - \hat{y}_k^{(i)})^2}$$
2. **SDR (Successful Detection Rate):** The percentage of predicted landmarks falling within strict clinical precision radii:
   - $z < 2\text{ mm}$ ($\sim 5\text{ px}$ on $512 \times 512$)
   - $z < 2.5\text{ mm}$ ($\sim 10\text{ px}$ on $512 \times 512$)
   - $z < 4\text{ mm}$ ($\sim 20\text{ px}$ on $512 \times 512$)

### The 4-Image Overfit Test & The Switch to EfficientNet-B4
Despite metric corrections, performance plateaued. To isolate whether the dataset or model capacity was at fault, an **overfit sanity check** was executed:
- **The Experiment:** Train and validate the model on the exact same 4 images.
- **The Result:** MobileNetV3-Small was **unable to overfit** to near-zero loss, confirming that its lightweight architecture lacked sufficient spatial inductive bias and capacity for sub-pixel landmark localization.
- **The Transition:** Switched to **EfficientNet-B4** (~19.3M parameters, 1792-dimensional latent feature vector). EfficientNet-B4 passed the 4-image overfit test immediately, showing strong feature representation capabilities.

---

## 🎨 Data Augmentation Strategy

### Geometric vs. Photometric Augmentation
- **The Geometric Dilemma:** Standard spatial augmentations (rotations, translations, affine shearing) shift anatomical structures. Applying them requires complex matrix recalculations for all 38 coordinate labels on each image.
- **The Solution (Photometric Augmentation):** Alter pixel intensity distributions without displacing anatomical landmarks:
  - **Random Brightness:** Simulates underexposed or overexposed X-ray detector plates.
  - **Random Contrast:** Simulates variation in bone-to-soft-tissue radiopacity.
  - **Random Sharpness / Jitter:** Prevents the network from relying on artificial edge artifacts.

### Offline vs. Online Augmentation
| Augmentation Strategy | Description | Verdict |
| :--- | :--- | :--- |
| **Offline Augmentation** | Pre-generate transformed images and store them on disk. The network sees the same static transformed set every epoch. | ❌ Suboptimal: Inflates disk storage and causes repetitive patterns. |
| **Online (On-the-Fly)** | Dynamically apply stochastic photometric perturbations in RAM on each batch during training. | ✅ **Selected:** Every epoch presents unique subtle variations, boosting clinical generalization. |

---

## ⚡ Systems & Pipeline Engineering (4 Bottlenecks Solved)

During the iterative training process on Google Colab and local environments, four critical systems bottlenecks were identified and resolved:

```
[Bottleneck 1] CPU Data Starvation   ──► Solution: num_workers=2 & pin_memory=True in DataLoader
[Bottleneck 2] Drive Network Latency ──► Solution: Live checkpoints to /content/ + End-of-run batch sync
[Bottleneck 3] Disk Over-saving      ──► Solution: Conditional checkpointing (save only when val_sdr improves)
[Bottleneck 4] 120,000 Disk Reads    ──► Solution: Pre-caching resized 512x512 images directly into RAM
```

1. **CPU Data Starvation:**
   - *Problem:* The GPU sat idle between batches because the single-threaded CPU was slow at applying photometric transformations.
   - *Solution:* Configured `num_workers=2` and `pin_memory=True` in the PyTorch `DataLoader`, enabling asynchronous batch prefetching in pinned host memory while the GPU computes the forward/backward passes.
2. **Network Upload Latency:**
   - *Problem:* Writing `.pth` weights directly to mounted Google Drive (`/content/drive/MyDrive/`) froze the training loop on every epoch waiting for network I/O.
   - *Solution:* Rerouted active training checkpoints to Colab's high-speed local NVMe storage (`/content/`), staging cloud synchronization as a single batch operation after training completed.
3. **Unnecessary I/O Operations (Over-saving):**
   - *Problem:* Unconditionally saving weight files on every epoch wasted I/O cycles and cluttered storage with sub-optimal checkpoints.
   - *Solution:* Built **conditional model checkpointing** that monitors `best_sdr` and only triggers disk writes when validation metrics reach a new peak.
4. **Disk I/O and Resizing Bottleneck:**
   - *Problem:* In `data_processor.py`, `__getitem__` read `.bmp` images from disk and performed mathematical resizing to $512 \times 512$ on every call. Over 400 images across 300 epochs, this caused **120,000 repetitive disk reads and resize calculations**, ballooning epoch times to ~49 seconds.
   - *Solution:* Implemented **In-Memory RAM Caching** in `__init__`. High-resolution images are loaded and resized once at initialization and kept in `self.cached_images`. During training, batches are pulled from RAM in nanoseconds, eliminating disk latency completely.

---

## 🧠 Under the Hood: Training Mechanics & Mathematics

1. **Mini-Batch Gradient Descent & Adam Optimizer:**
   - Training dataset split into **40 mini-batches of 8 images** each (320 training samples, 80 validation samples).
   - Each epoch performs 40 optimization iterations.
2. **Parallel Forward Propagation:**
   - The batch tensor of shape `(8, 3, 512, 512)` passes through the network simultaneously.
   - The model computes 38 normalized coordinate outputs per image.
3. **Element-Wise & Batch Loss Computation:**
   - For each sample $i$ and landmark coordinate $j \in [1, 38]$, the element-wise squared error is calculated:
     $$\mathcal{L}_{\text{sample}}^{(i)} = \sum_{j=1}^{38} \left(y_{\text{pred}}^{(i, j)} - y_{\text{true}}^{(i, j)}\right)^2$$
   - The scalar batch loss is the Mean Squared Error (MSE):
     $$\mathcal{L}_{\text{batch}} = \frac{1}{B} \sum_{i=1}^{B} \mathcal{L}_{\text{sample}}^{(i)}$$
4. **Backpropagation & Adaptive Weight Updates:**
   - Gradients are backpropagated through the computational graph.
   - The **Adam optimizer** adapts per-parameter learning rates using first and second moment vector estimations:
     $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
5. **Loss Tracking & Automated Peak Selector:**
   - Training loss, validation loss, and their divergence ($\Delta_{\text{loss}}$) are tracked per epoch to detect early-stage overfitting or underfitting.
   - An automated script scans training logs across all saved epochs to identify the exact checkpoint with the global maximum SDR.

### Model Performance & Results
- **Baseline (100 Epochs, No Augmentation):** $\text{SDR} = \mathbf{63.22\%}$
- **Full Training (Extended Epochs + Online Photometric Augmentation):** $\text{SDR} = \mathbf{80.28\%}$

---

## 📐 Orthodontic Diagnostics: Steiner Analysis

Once the 19 anatomical landmarks are localized, the mathematical engine calculates the classic **Steiner Cephalometric Analysis** using vector geometry:

$$\vec{v}_1 = \vec{P}_1 - \vec{V}, \quad \vec{v}_2 = \vec{P}_2 - \vec{V}$$
$$\theta = \arccos\left(\frac{\vec{v}_1 \cdot \vec{v}_2}{\|\vec{v}_1\| \|\vec{v}_2\|}\right)$$

| Diagnostic Angle | Anatomical Reference | Clinical Significance | Normal Range |
| :--- | :--- | :--- | :--- |
| **SNA Angle** | Sella (S) – Nasion (N) – Point A (A) | Maxillary anteroposterior position relative to cranial base | $82^\circ \pm 2^\circ$ |
| **SNB Angle** | Sella (S) – Nasion (N) – Point B (B) | Mandibular anteroposterior position relative to cranial base | $80^\circ \pm 2^\circ$ |
| **ANB Angle** | Point A (A) – Nasion (N) – Point B (B) | Intermaxillary sagittal discrepancy ($\text{SNA} - \text{SNB}$) | $2^\circ \pm 2^\circ$ |

### Skeletal Classification Logic
- **Class I (Normal skeletal relationship):** $0^\circ \le \text{ANB} \le 4^\circ$
- **Class II (Maxillary prognathism / Mandibular retrognathism):** $\text{ANB} > 4^\circ$
- **Class III (Mandibular prognathism / Maxillary retrognathism):** $\text{ANB} < 0^\circ$

---

## 🧰 Tech stack

Python · PyTorch · torchvision (EfficientNet-B4) · OpenCV · NumPy · Pillow · Streamlit · MATLAB (ISBI 2015 evaluation code)

## 📁 Project Structure

```
├── server.py               # FastAPI server: serves web/ and the /api/analyse model endpoint
├── web/                    # Website: image box, looping schematic, results (HTML, CSS, JS, fonts, dataset stats)
├── app.py                  # Streamlit interactive dark-mode medical dashboard
├── data_processor.py       # PyTorch Dataset with RAM-caching & photometric transforms
├── model_trainer.py        # Model architecture, training loop & ISBI metrics (MRE/SDR)
├── diagnostic_math.py      # Steiner analysis vector trigonometry (SNA, SNB, ANB)
├── visual_renderer.py      # OpenCV skull overlay renderer for landmark & line overlays
├── prepare_data.py         # Data preprocessing and formatting utility
├── render_skull.py         # Standalone rendering and test scripts
├── requirements.txt        # Project dependencies
├── .gitignore              # Git exclusions for models, datasets, and cache
└── README.md               # Detailed technical documentation
```

---

## 🚀 Installation & Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/dentavision-ai.git
cd dentavision-ai
```

### 2. Set Up a Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Website
```bash
python server.py
```
Open http://127.0.0.1:8000 and drop a lateral cephalogram into the image box. Next to it, an animated schematic built from the dataset loops through how the analysis works. Put `model_weights.pth` next to `server.py` to get real predictions; without it, the tool runs in a clearly labelled demo mode.

The Streamlit dashboard is still available with `streamlit run app.py`.

### 5. Train or Fine-Tune the Model
```bash
python model_trainer.py
```

---

## 📜 Acknowledgements & References
- **Dataset:** 400 Lateral Cephalometric Radiographs benchmarked against the **ISBI 2015 Challenge on Cephalometric X-ray Analysis**.
- **Backbone Architecture:** Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
- **Diagnostic Foundation:** Steiner, C. C. (1953). *Cephalometrics for you and me*. American Journal of Orthodontics.
