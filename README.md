# 🪨 Digital Rock Classification from Images

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-189FDD) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Identifies the rock type in a photo using hand-crafted image features and classical machine learning: **53 rock types**, 4,643 images, 820 features per image.

## 📊 Results

| Model | Accuracy |
|---|---|
| **SVM** | **95.1%** |
| XGBoost | 93.7% |
| Logistic Regression | 88.9% |
| Random Forest | 64.3% |

Classes were balanced with SMOTE before the split, so the test set contains synthetic samples; accuracy on new real
photos will be somewhat lower.

## ⚙️ How it works

1. **Feature extraction** (OpenCV, scikit-image, mahotas), run in parallel: histogram equalisation and blur, then
   texture (GLCM contrast, energy, homogeneity…, Haralick), colour statistics, shape and statistical features.
2. Cleaning: duplicate rows removed, labels encoded, features scaled.
3. Balancing with SMOTE, feature selection with `SelectKBest`, hyperparameter search with Optuna.
4. Four classifiers compared; `classify_rock()` predicts the type of a new image with every model.

## 📁 Data

Put one folder per rock type in `data/Rocks/<rock type>/*.jpg`. Extracted features are cached in
`data/rock_features.csv`.

## 🚀 Run it

```bash
pip install opencv-python scikit-image mahotas pandas numpy scikit-learn xgboost imbalanced-learn optuna tqdm seaborn jupyter
jupyter notebook "Digital_Rock_segmentation.ipynb"
```

---

Built by **Zeyad Tantawy** · [LinkedIn](https://www.linkedin.com/in/zeyad-tantawy-6a5859314/) · [GitHub](https://github.com/Zeyad-Tantawy1)
