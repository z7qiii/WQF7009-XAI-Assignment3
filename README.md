# WQF7009 Explainable AI – Assignment 3

Pneumonia classification on chest X-rays and explanation of the model's predictions.

**Student:** Zayed Yasir Mayoof (25071063)
**Course:** WQF7009 Explainable Artificial Intelligence, Universiti Malaya
**Lecturer:** Prof. Dr. Loo Chu Kiong

## Contents
- `XAI_Assignment3.ipynb`: full notebook (data preparation, three models, Grad-CAM, LIME and explanation checks), run end to end with outputs
- `figures/`: all figures used in the report

## Summary
- **Data:** Kaggle *Chest X-Ray Images (Pneumonia)*, re-split by patient after removing duplicates (4,178 / 810 / 836 images)
- **Models:** VGG16 fine-tuned (test F1 0.984), VGG16 features + logistic regression (0.967), small CNN (0.964)
- **XAI:** Grad-CAM and LIME on the fine-tuned VGG16, plus a sanity check, lung-mask localisation, lung-only test, deletion test and LIME stability test

## How to run
Open the notebook in Google Colab with a T4 GPU and choose *Runtime → Run all*. The dataset downloads automatically with `kagglehub`, and outputs are saved to Google Drive (`MyDrive/XAI_Assignment3`).
