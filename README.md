# Neuro-Symbolic Fall Detection (Monocular 2D)

This repository presents an implementation of a **neuro-symbolic fall detection system** designed for **monocular 2D camera environments**.  
The proposed approach integrates **deep learning–based skeleton action recognition** with **symbolic reasoning grounded in depth-aware geometric constraints**, enabling reliable detection of fall events even in **multi-person and occluded scenarios**.

---

## 🔍 Overview

The system performs fall detection by integrating two complementary components:

- **Neuro component**  
  Skeleton-based temporal action recognition using **ST-GCN**

- **Symbolic component**  
  Rule-based fall reasoning based on **depth-aware, neck-centered skeleton coordinates**

A single **monocular RGB camera** is used as the sole sensing modality, making the system particularly suitable for real-world surveillance environments where **multiple cameras or dedicated depth sensors are not available**.

---

## 🧠 Neuro Component (Skeleton-based ST-GCN)

- Human skeletons are extracted from monocular RGB video sequences  
- Each skeleton is represented as a **temporal sequence of 2D joint coordinates**  
- Temporal action recognition is conducted using **ST-GCN**  
- The model learns characteristic motion patterns associated with both **fall events** and **normal activities**

This component provides **data-driven temporal inference** based on the underlying dynamics of skeletal motion.

---

## 📐 Symbolic Component (Depth-aware Rule-based Reasoning)

To complement the neural model, a symbolic fall detection rule is employed:

- A **neck-centered coordinate** is computed from the extracted skeleton joints  
- The **vertical displacement and temporal trajectory** of this coordinate are analyzed  
- A fall event is identified when the neck-centered coordinate exceeds a predefined **geometric threshold**

This symbolic reasoning layer improves **interpretability and robustness**, particularly in situations involving **ambiguous or borderline motion patterns**.

---

## 📊 Dataset

The experiments in this project were conducted using a dataset designed for neuro-symbolic fall detection research.

- Dataset repository: https://github.com/DGU-CSDC-Lab/neuro-symbolic_data


---
## 📦 Dependencies

- **ST-GCN** (skeleton-based action recognition)  
- **Depth-Anything V2** (monocular depth estimation)

---
## ▶ Run

```text
# 1. Repository clone (with submodules)
git clone --recurse-submodules https://github.com/DGU-CSDC-Lab/neuro-symbolic_fall-detection.git
cd neuro-symbolic_fall-detection

# 2. Place test video and background image
# - Copy the test video file into the "inputs" directory
# - Copy a background image of the same scene (empty space) into the "inputs" directory
#   (This step is done manually by the user)

# 3. Compute transformation matrix W for 3D coordinate conversion
python modules/depth_estimation/calculate_angle.py

# 4. Generate depth values for each frame of the test video
#    (Depth results are saved as pkl.gz files)
python modules/depth_estimation/video2depthpkl.py

# 5. Run neuro-symbolic fall detection inference
#    - ST-GCN action recognition results
#    - Depth-based symbolic fall detection results
#    are generated in the "outputs" directory
python rtmo_main.py

# 6. Integrate ST-GCN predictions and depth-based fall detection results
python rollingsum.py
