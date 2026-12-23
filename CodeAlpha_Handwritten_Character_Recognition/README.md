# InkLens Vision — Handwritten Character Recognition (CodeAlpha Task 3)

Interactive handwritten digit (`0–9`) recognition studio combining real-time client-side neural inference, multi-model consensus voting, image preprocessing, confusion-matrix diagnostics, and error analysis.

## Highlights
- **Live Draw Studio:** Smooth pointer-enabled HTML5 canvas executing exported **MLP Neural Network (`96 → 48 → 10`)** and **Logistic Softmax** weights directly in-browser with zero broken third-party canvas dependencies.
- **Real-Time Tensor & Spectrum:** Displays the centered `8×8` pixel tensor fed to the model, Top-3 confidence bars, live `0–9` probability spectrum, and dual-engine agreement badge.
- **Image Upload & 5-Model Consensus:** Auto-inverts white-paper photos, crops/normalizes uploaded PNG/JPG digits, and runs majority-vote inference across **MLP**, **SVM (RBF)**, **Random Forest**, **KNN**, and **Logistic Regression**.
- **Error Lab & Benchmarks:** Strict unaugmented 20% holdout evaluation on the **UCI Handwritten Digits** dataset (`load_digits`) with training-only spatial augmentation (shifts + mild rotations), `10×10` confusion matrix heatmap, and hard misclassification gallery.

## Project Structure
```text
CodeAlpha_Handwritten_Character_Recognition/
├── src/
│   ├── app.py
│   └── model.py
├── README.md
├── requirements.txt
└── SRS.md