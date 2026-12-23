# Software Requirements Specification (SRS)
## InkLens Vision — Handwritten Digit Recognition Studio

### 1. Purpose
Develop an interactive, CPU-efficient computer vision web application for **CodeAlpha Task 3: Handwritten Character Recognition** capable of classifying handwritten digits (`0–9`) from live freehand canvas strokes and uploaded images.

### 2. Scope & Dataset
- **Dataset:** UCI Optical Recognition of Handwritten Digits (`sklearn.datasets.load_digits`, 1,797 grayscale `8×8` handwritten digit images across classes `0–9`).
- **Models Evaluated:**
  1. Multi-Layer Perceptron Neural Network (`MLPClassifier`, `96 → 48 → 10`, ReLU)
  2. Support Vector Machine (`SVC`, RBF kernel)
  3. Random Forest Classifier (`140` trees)
  4. K-Nearest Neighbors (`k=5`, distance-weighted)
  5. Multinomial Logistic Regression (Softmax baseline)
- **Augmentation Policy:** Random spatial shifts (`±1 px`) and mild rotations (`±12°`) are applied strictly to the **80% training split** to improve generalization on freehand drawings without leaking into the **20% holdout test split**.

### 3. Functional Requirements
- **FR-1 (Live Drawing Canvas):** Smooth pointer-based HTML5 canvas (`240×240`) supporting brush resizing, undo, clear, and PNG export, running exported neural-network and softmax weights in-browser for real-time inference.
- **FR-2 (Preprocessing & Auto-Inversion):** Bounding-box crop, aspect-ratio padding (`1.28×`), background floor suppression, optional auto-inversion for dark-on-light paper photos, and peak-normalized `8×8` tensor resizing.
- **FR-3 (Multi-Model Consensus):** Run uploaded or holdout images across all 5 Python classifiers simultaneously and report majority-vote consensus alongside per-model confidence.
- **FR-4 (Error Analysis & Benchmarks):** Provide holdout `Accuracy`, `Precision`, `Recall`, `F1-Score`, per-digit `F1` breakdown, `10×10` confusion matrix heatmap, and an explorer for misclassified test digits.

### 4. Non-Functional Requirements
- **Compatibility:** Pure CPU stack (`numpy`, `scikit-learn`, `Pillow`, `streamlit`) engineered for fast execution on standard laptops without GPU dependencies or brittle third-party canvas wrappers.
- **Performance:** Trained model bundles cached via `@st.cache_resource`; live canvas inference executes client-side with minimal latency.
- **Scope Note:** Focused on digits (`0–9`) for zero-download reproducibility and instant local execution; extendable to `A–Z` characters via EMNIST datasets when offline storage/GPU resources are available.