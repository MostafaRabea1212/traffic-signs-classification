# Traffic Sign Recognition: NN vs CNN vs Transfer Learning (MobileNetV2)

Deep Learning image classification project comparing **3 architectures** — **NN**, **CNN**, and **Transfer Learning (MobileNetV2)** — on the [Traffic Signs Preprocessed (GTSRB) dataset on Kaggle](https://www.kaggle.com/datasets/valentynsichkar/traffic-signs-preprocessed) (43 classes, 32×32 RGB).

Pre-trained weights for all 3 models and training histories are included so anyone can clone and run the notebook immediately without retraining.

## Dataset Splits

- **Train:** `86,989` images (`2,023` per class)
- **Validation:** `4,410` images
- **Test:** `12,630` images
- **Total:** `104,029` images (`data0.pickle` downloads automatically from Kaggle via `kagglehub` on first run)

## Model Comparison

| Model | Parameters | Test Loss | Test Accuracy (%) |
| :--- | ---: | ---: | ---: |
| **NN** | 1,718,827 | 0.7693 | 75.57 |
| **CNN** | 629,739 | 0.4009 | **89.24** |
| **Transfer Learning (MobileNetV2)** | 2,313,067 | 1.2072 | 75.96 |

## Project Files

- `traffic_signs_classification.ipynb` — Complete, simplified TensorFlow/Keras notebook (Data Augmentation + 3 models + curves + prediction demo)
- `nn_traffic.weights.h5` — Pre-trained NN weights (20 MB)
- `cnn_traffic.weights.h5` — Pre-trained CNN weights (7.3 MB)
- `tl_traffic.weights.h5` — Pre-trained MobileNetV2 Transfer Learning weights (22 MB)
- `histories.json` — Saved validation loss & accuracy histories
- `requirements.txt` — Python dependencies

## Quick Start

```bash
git clone https://github.com/MostafaRabea1212/traffic-signs-classification.git
cd traffic-signs-classification
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open `traffic_signs_classification.ipynb` in Jupyter, VS Code, or Google Colab and click **Run All**. It will automatically download `data0.pickle` from Kaggle, load the saved weights for all 3 models, display the comparison curves and test metrics, and run the prediction demo.
