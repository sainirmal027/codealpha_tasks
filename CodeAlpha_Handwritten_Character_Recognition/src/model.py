import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


def _shift_image(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(img)
    y_src_start = max(0, -dy)
    y_src_end = img.shape[0] - max(0, dy)
    x_src_start = max(0, -dx)
    x_src_end = img.shape[1] - max(0, dx)
    out[y_src_start + dy : y_src_end + dy, x_src_start + dx : x_src_end + dx] = img[
        y_src_start:y_src_end, x_src_start:x_src_end
    ]
    return out


def _rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    rotated = pil.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
    arr = np.asarray(rotated, dtype=np.float32) / 255.0
    max_val = float(arr.max())
    if max_val > 0.05:
        arr = arr / max_val
    return arr


def _augment_training_set(
    X_train: np.ndarray, y_train: np.ndarray, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    aug_images = [X_train]
    aug_labels = [y_train]

    # Create one spatially varied copy (mild rotation + shift + stroke intensity jitter)
    jittered = np.zeros_like(X_train)
    for i in range(len(X_train)):
        img = X_train[i].reshape(8, 8)
        angle = float(rng.uniform(-13.0, 13.0))
        rot = _rotate_image(img, angle)
        dy = int(rng.choice([-1, 0, 1], p=[0.22, 0.56, 0.22]))
        dx = int(rng.choice([-1, 0, 1], p=[0.22, 0.56, 0.22]))
        shifted = _shift_image(rot, dy, dx)
        gamma = float(rng.uniform(0.75, 1.25))
        jittered[i] = np.clip(shifted**gamma, 0.0, 1.0).reshape(-1)

    aug_images.append(jittered)
    aug_labels.append(y_train.copy())

    return np.vstack(aug_images), np.concatenate(aug_labels)


def train_digit_bundle(seed: int = 42) -> dict:
    digits = load_digits()
    X_all = (digits.data.astype(np.float32) / 16.0).clip(0.0, 1.0)
    y_all = digits.target.astype(int)

    # Holdout split strictly on original unaugmented digits
    X_train_raw, X_test, y_train_raw, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=seed, stratify=y_all
    )

    X_train, y_train = _augment_training_set(X_train_raw, y_train_raw, seed=seed)

    models = {
        "MLP Neural Net": MLPClassifier(
            hidden_layer_sizes=(96, 48),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            learning_rate_init=0.003,
            max_iter=180,
            random_state=seed,
        ),
        "SVM (RBF)": SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=140, max_depth=18, random_state=seed, n_jobs=-1
        ),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "Logistic Regression": LogisticRegression(max_iter=600, C=2.0, random_state=seed),
    }

    metrics_rows = []
    conf_matrices = {}
    per_class_f1 = {}
    test_preds = {}
    test_probs = {}

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)

        test_preds[name] = y_pred
        test_probs[name] = y_prob
        conf_matrices[name] = confusion_matrix(y_test, y_pred, labels=list(range(10)))
        per_class_f1[name] = np.round(
            f1_score(y_test, y_pred, labels=list(range(10)), average=None, zero_division=0) * 100.0,
            1,
        )

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_test, y_pred)) * 100.0, 2),
                "Precision": round(
                    float(precision_score(y_test, y_pred, average="macro", zero_division=0)) * 100.0,
                    2,
                ),
                "Recall": round(
                    float(recall_score(y_test, y_pred, average="macro", zero_division=0)) * 100.0,
                    2,
                ),
                "Macro F1": round(
                    float(f1_score(y_test, y_pred, average="macro", zero_division=0)) * 100.0,
                    2,
                ),
            }
        )

    results_df = pd.DataFrame(metrics_rows).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

    # Export compact weights for zero-latency in-browser live drawing inference
    mlp = models["MLP Neural Net"]
    lr = models["Logistic Regression"]
    browser_weights = {
        "mlp": {
            "coefs": [np.round(w, 5).tolist() for w in mlp.coefs_],
            "intercepts": [np.round(b, 5).tolist() for b in mlp.intercepts_],
        },
        "logreg": {
            "coef": np.round(lr.coef_, 5).tolist(),
            "intercept": np.round(lr.intercept_, 5).tolist(),
        },
    }

    return {
        "models": models,
        "results": results_df,
        "conf_matrices": conf_matrices,
        "per_class_f1": per_class_f1,
        "X_test": X_test,
        "y_test": y_test,
        "test_preds": test_preds,
        "test_probs": test_probs,
        "n_train_raw": int(len(X_train_raw)),
        "n_train_aug": int(len(X_train)),
        "n_test": int(len(X_test)),
        "browser_weights": browser_weights,
    }


def preprocess_uploaded_image(
    pil_img: Image.Image, invert_mode: str = "Auto"
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Convert an arbitrary digit image into a centered, peak-normalized 8x8 tensor."""
    gray = pil_img.convert("L")
    if max(gray.size) > 512:
        gray.thumbnail((512, 512), Image.Resampling.LANCZOS)

    arr = np.asarray(gray, dtype=np.float32) / 255.0
    if arr.size == 0:
        return None

    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    border_med = float(np.median(border))

    if invert_mode == "Force Invert" or (invert_mode == "Auto" and border_med > 0.5):
        arr = 1.0 - arr

    border_after = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    bg_floor = min(0.55, max(0.0, float(np.median(border_after)) * 1.15))
    peak = float(arr.max())
    if peak - bg_floor < 0.04:
        return None

    cleaned = np.clip((arr - bg_floor) / max(1e-5, peak - bg_floor), 0.0, 1.0)
    cleaned[cleaned < 0.12] = 0.0

    ys, xs = np.where(cleaned > 0.12)
    if len(xs) == 0:
        return None

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    crop = cleaned[y_min : y_max + 1, x_min : x_max + 1]
    bh, bw = crop.shape

    side = max(20, int(round(max(bw, bh) * 1.28)))
    square = np.zeros((side, side), dtype=np.float32)
    oy = (side - bh) // 2
    ox = (side - bw) // 2
    square[oy : oy + bh, ox : ox + bw] = crop

    sq_u8 = np.clip(square * 255.0, 0, 255).astype(np.uint8)
    sq_pil = Image.fromarray(sq_u8)
    small_pil = sq_pil.resize((8, 8), Image.Resampling.LANCZOS)
    img_8x8 = np.asarray(small_pil, dtype=np.float32) / 255.0

    s_max = float(img_8x8.max())
    if s_max > 0.05:
        img_8x8 = img_8x8 / s_max

    return img_8x8.reshape(-1), img_8x8, sq_u8


def predict_all_models(bundle: dict, flat_64: np.ndarray) -> dict:
    sample = flat_64.reshape(1, -1)
    rows = []
    votes = []
    prob_sum = np.zeros(10, dtype=np.float64)

    for name, clf in bundle["models"].items():
        probs = clf.predict_proba(sample)[0]
        pred = int(np.argmax(probs))
        conf = float(probs[pred]) * 100.0
        votes.append(pred)
        prob_sum += probs
        rows.append(
            {
                "Model": name,
                "Prediction": pred,
                "Confidence (%)": round(conf, 1),
                "probs": probs,
            }
        )

    vote_counts = pd.Series(votes).value_counts()
    consensus_digit = int(vote_counts.index[0])
    agree_count = int(vote_counts.iloc[0])
    avg_probs = prob_sum / len(bundle["models"])

    return {
        "rows": rows,
        "consensus_digit": consensus_digit,
        "agree_count": agree_count,
        "total_models": len(bundle["models"]),
        "avg_probs": avg_probs,
    }


def get_error_cases(bundle: dict, model_name: str, limit: int = 12) -> list[dict]:
    y_test = bundle["y_test"]
    y_pred = bundle["test_preds"][model_name]
    y_prob = bundle["test_probs"][model_name]
    X_test = bundle["X_test"]

    wrong_idx = np.where(y_pred != y_test)[0]
    cases = []
    for idx in wrong_idx:
        pred = int(y_pred[idx])
        cases.append(
            {
                "test_idx": int(idx),
                "true_label": int(y_test[idx]),
                "pred_label": pred,
                "confidence": round(float(y_prob[idx, pred]) * 100.0, 1),
                "img_8x8": X_test[idx].reshape(8, 8),
            }
        )

    cases.sort(key=lambda c: c["confidence"], reverse=True)
    return cases[:limit]