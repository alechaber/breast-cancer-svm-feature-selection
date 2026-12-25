# Breast Cancer Classification with a Smaller SVM

Can a support vector machine (SVM) separate malignant from benign breast tumors with fewer measurements? This project uses L1 regularization to cut 30 features to 8, then compares the smaller model with the full one.

**Author:** Alec Haber. Coursework for Machine Learning and Data Science for Bioinformatics, NYU Tandon, Fall 2026.

## Results

Five-fold cross-validation on the 455 training tumors, linear SVM with C = 0.1:

| Features | CV accuracy | Support vectors |
|---|---:|---:|
| All 30 | 0.976 | 56 |
| 8 chosen by L1 | 0.974 | 71 |

On the 114 held-out tumors, the 8-feature model got 111 right (0.974):

| | Predicted malignant | Predicted benign |
|---|---:|---:|
| **Malignant** | 39 | 3 |
| **Benign** | 0 | 72 |

All three errors were malignant tumors called benign, which is the more serious mistake in diagnosis.

The 8 features are mean concave points, radius error, and the worst radius, texture, smoothness, concavity, concave points and symmetry.

![Cross-validation accuracy and number of features kept, for L1 and L2 penalties](figures/l1_l2_regularization.png)

## Data

Breast Cancer Wisconsin (Diagnostic), loaded from scikit-learn: 569 tumors (212 malignant, 357 benign) and 30 features measured from cell nuclei in digitized images.

## Methods

1. Split 80/20, stratified by diagnosis.
2. Compare linear and radial kernels over five values of C with 5-fold cross-validation. The scaler is refitted inside each fold.
3. Compare L1 and L2 penalties over nine values of C.
4. Keep the features with non-zero L1 weights at C = 0.03, then retune the SVM on them.
5. Score the chosen model on the test set.

## Limitations

- The 8 features were chosen using the whole training set, before the smaller model was cross-validated. Its CV accuracy of 0.974 is therefore likely to be optimistic. Choosing features inside each fold would fix this.
- Two default SVMs were also scored on the test set early on, to show the effect of scaling. Those scores were not used to choose the final model.
- The test set is small, so one tumor changes accuracy by 0.9 percentage points.

This is a course project and is not intended for clinical use.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook breast_cancer_svm.ipynb
```

The data comes with scikit-learn, so there is nothing else to download.
