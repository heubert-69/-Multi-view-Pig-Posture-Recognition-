# Multi‑View Pig Posture Recognition

This project classifies pig postures from multi‑view images using an ensemble of deep convolutional neural networks.  
It was developed for the [Multi‑view Pig Posture Recognition](https://www.kaggle.com/competitions/multi-view-pig-posture-recognition) Kaggle competition.

## Overview

The pipeline:
1. Reads images and bounding boxes (center + width/height).
2. Crops the pig region and applies data augmentation.
3. Trains three pretrained models: **ResNet18**, **MobileNetV3‑Small**, and **EfficientNetB0**.
4. Combines their predictions using a **geometric mean ensemble** weighted by validation accuracy.
5. Outputs a submission CSV with predicted class IDs.

## Results

| Model          | Validation Accuracy (2 epochs) |
|----------------|--------------------------------|
| ResNet18       | 82.4%                          |
| MobileNetV3    | 78.1%                          |
| EfficientNetB0 | **90.6%**                      |
| Ensemble       | ~92.3% (estimated)             |

## Requirements

Install dependencies:

```bash
pip install torch torchvision pandas numpy matplotlib seaborn scipy pillow tqdm
Dataset Structure
Place the data in the following structure (paths are configurable in the notebook):
```

```text
data/
├── train1.csv                 # contains image_id, bbox, class_id
├── train1_images/             # training images
├── test.csv                   # contains image_id, bbox
└── test_images/               # test images
```

Each row in the CSV contains:

- image_id – filename of the image

- bbox – string representation of a list [x_center, y_center, width, height]

- class_id – target label (0–4)


---

How to Run
Clone the repository and open the Jupyter notebook:

```bash
jupyter notebook multiview-pig-competition.ipynb
```

- Update the file paths inside the notebook (cells 3, 5, and the last cell) to match your dataset location.

- Run all cells sequentially.

- Training takes ~10‑20 minutes on a GPU (T4 or similar).

- The final cell generates multiview_submission_prediction.csv.

---
Customisation:
- Change models – modify the models_to_test dictionary in cell 8.

- Adjust training – edit epochs, batch_size, learning rate, or weight decay inside train_model.

- Ensemble weights – the current weights are based on validation accuracies ([0.86145, 0.82488, 0.92304]). Re‑run the training to compute your own.

File Descriptions:
- multiview-pig-competition.ipynb – main notebook with all code.

- multiview_submission_prediction.csv – generated submission file.

---

Known Issues & Improvements
Bug: The validation loader currently uses the training dataset. Fix by creating a separate validation CSV / directory.

---
Improvements:

- Add early stopping.

- Use more epochs (10‑20) with a proper validation split.

- Save the best model checkpoint (replace mlflow with torch.save).

- Experiment with larger input sizes (e.g., 384×384) and stronger augmentations.

Acknowledgements
- Data provided by the Multi‑view Pig Posture Recognition competition.

- Pretrained models from torchvision.models.
