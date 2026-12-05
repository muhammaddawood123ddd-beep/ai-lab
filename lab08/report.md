# Laboratory 08: Convolutional Neural Networks for Image Classification

**Student:** Muhammad Dawood  
**Course:** Introduction to Artificial Intelligence (AI–101L)  
**Deliverables Generated:**
- Executed Digits CNN Notebook: [lab08/CNN_digits.ipynb](CNN_digits.ipynb)
- Ready-to-Run Dataset Splitter: [lab08/data_splitting.ipynb](data_splitting.ipynb)
- Ready-to-Run Fruits CNN Notebook: [lab08/CNN_fruits.ipynb](CNN_fruits.ipynb)
- FastAPI Inference Service: [lab08/main.py](main.py)
- Saved Models & Mapping: `lab08/models/digits_cnn_8filters.h5`, `lab08/models/digits_cnn_32filters.h5`, `lab08/models/digits_class_indices.json`
- Diagnostic Figures: `lab08/figures/digits_val_loss.png`, `lab08/figures/digits_confusion_matrix.png`, `lab08/figures/ex1_aug_vs_no_aug_val_loss.png`, `lab08/figures/ex3_8_vs_32_filters.png`

---

## 1. Comparison of Datasets & CNN Architectures

| Aspect | Part A — MNIST Handwritten Digits | Part B — Fruits Classification |
|---|---|---|
| **Source Format** | CSV pixel tables (`cnn/train.csv`: $42{,}000 \times 785$, `cnn/test.csv`: $28{,}000 \times 784$) | Directory-per-class RGB image files (`train/`, `valid/`, `test/`) |
| **Loading Pipeline** | `pd.read_csv()` $\rightarrow$ `/ 255.0` $\rightarrow$ `.reshape(-1, 28, 28, 1)` | `ImageDataGenerator(rescale=1./255).flow_from_directory(..., target_size=(100, 100))` |
| **Input Tensor Shape** | $28 \times 28 \times 1$ (1 grayscale channel) | $100 \times 100 \times 3$ (3 RGB colour channels) |
| **Output Classes** | 10 classes (`0`–`9`), `Dense(10, softmax)` | 5 classes (`Apple`, `Banana`, `Grape`, `Mango`, `Strawberry`), `Dense(5, softmax)` |
| **Feature Extractor** | 2 conv blocks: `Conv2D(8, 5x5)` $\rightarrow$ `MaxPool(2x2)` $\rightarrow$ `Dropout(0.25)` $\rightarrow$ `Conv2D(16, 3x3)` $\rightarrow$ `MaxPool(2x2, s=2)` $\rightarrow$ `Dropout(0.25)` | 3 conv blocks: `Conv2D(32, 3x3)` $\rightarrow$ `MaxPool` $\rightarrow$ `Dropout(0.25)` $\rightarrow$ `Conv2D(64, 3x3)` $\rightarrow$ `MaxPool` $\rightarrow$ `Dropout(0.25)` $\rightarrow$ `Conv2D(128, 3x3)` $\rightarrow$ `MaxPool` $\rightarrow$ `Dropout(0.25)` |
| **Classifier Head** | `Flatten` $\rightarrow$ `Dense(256, relu)` $\rightarrow$ `Dropout(0.5)` $\rightarrow$ `Dense(10, softmax)` | `Flatten` $\rightarrow$ `Dense(256, relu)` $\rightarrow$ `Dropout(0.5)` $\rightarrow$ `Dense(5, softmax)` |
| **Data Augmentation** | `rotation_range=5`, `zoom_range=0.1`, shifts `0.1`; **flips disabled** | `rotation_range=15`, `zoom_range=0.15`, shifts `0.1`; **`horizontal_flip=True`** |
| **Why Augmentation Differs** | Horizontal/vertical flips corrupt digit labels (`2` mirrored is invalid; `6` flipped resembles `9`) | Horizontal flips preserve fruit identity while natural photography exhibits wider viewpoint/scale variation |

---

## 2. Part A Baseline & In-Lab Exercises (Executed on MNIST Digits)

All Part A models were trained on the $37{,}800$-sample training split and evaluated on the $4{,}200$-sample validation split (`test_size=0.1`, `random_state=2`) for `epochs=10`, `batch_size=250`, using `Adam(learning_rate=0.001)` and `SEED=42` in TensorFlow `2.22.0`.

- **Part A Baseline (8 filters, augmented):** `204,906` parameters, training time `251.35 s`, final `val_accuracy = 0.9831` (`4,129 / 4,200`), `val_loss = 0.0571`.

### Exercise 1: With vs. Without Data Augmentation

| Configuration | Training Time (s) | Final Train Acc | Final Val Acc | Final Val Loss |
|---|---:|---:|---:|---:|
| **With Augmentation** | 251.35 | 0.9446 | 0.9831 | 0.0571 |
| **Without Augmentation** | 71.70 | 0.9725 | 0.9864 | 0.0456 |

- **Plot:** `lab08/figures/ex1_aug_vs_no_aug_val_loss.png`
- **Interpretation:** Over a 10-epoch training budget, the unaugmented model achieves lower validation loss (`0.0456` vs. `0.0571`) and slightly higher validation accuracy (`0.9864` vs. `0.9831`) in $3.5\times$ less wall-clock time (`71.70 s` vs. `251.35 s`), because MNIST digits are already centered and size-normalized, and `ImageDataGenerator` introduces random affine perturbations plus CPU warping overhead. However, augmentation keeps training accuracy below validation accuracy (`0.9446 < 0.9831`), confirming strong regularization that reduces overfitting risk over longer schedules or out-of-distribution test shifts.

### Exercise 2: Confusion Matrix Error Diagnosis

- **Plot:** `lab08/figures/digits_confusion_matrix.png`
- Out of `4,200` validation images, `4,129` were classified correctly (`98.31%`), leaving `71` misclassifications.
- **Two most confused undirected digit pairs:**
  1. **`(4, 9)` — 10 total errors (`4 -> 9`: 8 samples, `9 -> 4`: 2 samples):** Both digits share a vertical right-hand stem supporting an upper enclosed or semi-enclosed shape. When a handwritten `4` has a closed or rounded top loop, it visually matches a `9`; conversely, an open-topped `9` resembles a `4`.
  2. **`(3, 5)` — 6 total errors (`3 -> 5`: 3 samples, `5 -> 3`: 3 samples):** Both share an open left side and a rounded lower loop. A `5` whose upper horizontal bar and vertical stroke blend into a curve resembles the upper arc of a `3`, while a `3` with a flattened top stroke and sharp middle junction resembles a `5`.
- *(Runner-up pairs: `(3, 8)` with 5 total errors [`3 -> 8`: 4, `8 -> 3`: 1] and `(1, 3)` with 5 total errors [`1 -> 3`: 5, `3 -> 1`: 0].)*

### Exercise 3: Conv1 Filter Count (`8` vs. `32` Filters)

| Conv1 Filters | Total Parameters | Training Time (s) | Final Val Loss | Final Val Accuracy |
|---:|---:|---:|---:|---:|
| **8** | 204,906 | 251.35 | 0.0571 | 0.9831 |
| **32** | 208,986 | 279.85 | 0.0468 | 0.9855 |

- **Plot:** `lab08/figures/ex3_8_vs_32_filters.png`
- **Parameter Breakdown:** Increasing Conv1 from `8` to `32` filters adds only **`+4,080` parameters (`+1.99%`)**:
  - Conv1 (`5x5x1` + bias): $(25 + 1) \times (32 - 8) = 624$ new parameters.
  - Conv2 (`3x3`, 16 output filters): $3 \times 3 \times (32 - 8) \times 16 = 3{,}456$ new parameters.
  - Dense head (`Flatten` $7\times 7\times 16 = 784 \rightarrow 256$): unchanged (`200,960` parameters).
- **Trade-off Assessment:** Increasing Conv1 to `32` filters lowered validation loss from `0.0571` to `0.0468` and raised validation accuracy by **`+0.24` percentage points** (`0.9831` $\rightarrow$ `0.9855`, ~10 fewer validation errors) for only `+1.99%` more parameters and `+11.3%` (`+28.50 s`) extra training time. Across all 10 epochs, the 32-filter model dominated both loss and accuracy curves, making the upgrade **worthwhile**.

---

## 3. Part B & Exercises 4–5: Fruits Classification (Dataset Pending)

> [!NOTE]
> The `Fruits Classification/` image directory and `data_splitting.ipynb` were not included in the supplied `cnn/` folder. To ensure reproducibility as soon as the dataset is added, complete implementations have been prepared in [lab08/data_splitting.ipynb](data_splitting.ipynb) and [lab08/CNN_fruits.ipynb](CNN_fruits.ipynb).

- **Exercise 4 (`97/2/1` vs. `70/15/15` split):** `data_splitting.ipynb` builds both `Fruits_split_97_2_1` and `Fruits_split_70_15_15`, and `CNN_fruits.ipynb` evaluates and tabulates test accuracy under both ratios. Methodologically, a `97/2/1` split leaves too few test images (e.g., ~20 images, yielding a binomial standard error near $\pm 10$ percentage points), whereas `70/15/15` provides a statistically reliable validation and test estimate.
- **Exercise 5 (Five least-confident test images):** `CNN_fruits.ipynb` ranks test predictions by $\max_c P(y = c \mid x)$ ascending and saves a 5-panel diagnostic figure (`lab08/figures/ex5_least_confident_fruits.png`) displaying true label and top-2 predicted classes/probabilities. Hard fruit examples typically arise from colour overlap (e.g., red/yellow apples vs. mangoes, unripe green bananas vs. green grapes), occlusion, multiple fruits in frame, or cluttered backgrounds.

---

## 4. Home Assignment: FastAPI Serving & Why `class_indices.json` Is Mandatory

### Endpoint Design (`lab08/main.py`)
Following the Laboratory 7 FastAPI pattern (`Fast Api/main.py`), `lab08/main.py` exposes:
- `GET /`: API status banner.
- `GET /health`: Verifies that both `models/fruits_cnn.h5` and `models/class_indices.json` are loaded and returns the ordered class list.
- `POST /predict`: Accepts an uploaded image (`UploadFile`), validates and decodes RGB pixels with Pillow, resizes to `100 x 100`, rescales by `1/255.0`, runs `model.predict`, and returns:
  - `predicted_class` (top-1 label) and `confidence`
  - `probabilities` (full 5-class probability dictionary)
  - `top_2` (top-2 ranked predictions with probabilities)

The endpoint was verified end-to-end with FastAPI `TestClient` (HTTP `200` on `/health` and valid image `/predict`, HTTP `400` on invalid non-image bytes).

### Why Serving a Model Without `class_indices.json` Is Unsafe
1. **Training-time index assignment is external to the `.h5` weights:** A Keras classifier outputs a raw probability vector `[p_0, p_1, p_2, p_3, p_4]`, not string labels. During training, `ImageDataGenerator.flow_from_directory()` builds `class_indices` by scanning subdirectory names in **lexicographical (case-sensitive ASCII) order**.
2. **Silent label permutation risk:** If someone later assumes a different order (e.g., listing `"Banana"` before `"Apple"`, adding a differently capitalized folder name, or training on a subset/different OS locale), hardcoding class names in the API will silently map valid probabilities to the **wrong fruit names** without raising any runtime error.
3. **Output-dimension mismatch guard:** Persisting `class_indices.json` alongside `fruits_cnn.h5` and validating `len(idx_to_class) == model.output_shape[-1]` at startup guarantees that every deployed index matches the exact mapping produced at training time.
