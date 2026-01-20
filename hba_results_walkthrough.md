# HBA Feature Selection Results

The Honey Badger Algorithm (HBA) was applied to select 5, 10, 15, and 20 features from the Breast Cancer dataset.
Baseline classification was performed on all 30 features.
Filter metrics (ReliefF, Information Gain, Chi-Square) were calculated to assess feature quality.

## Visualizations

### 1. Accuracy Comparison (Bar Chart)
Grouping GNB, RF, and KNN performance for each feature count.
![Accuracy Comparison](hba_accuracy_bar.png)

### 2. Accuracy Trend (Line Plot)
Showing how accuracy changes as feature count increases.
![Accuracy Trend](hba_accuracy_trend.png)

### 3. Feature Quality (ReliefF, IG, Chi2)
The normalized quality of the selected features based on filter methods.
![Feature Quality](hba_feature_quality.png)

## Baseline Results (All 30 Features)
| Classifier | Accuracy | F1 Score (Weighted) |
| :--- | :--- | :--- |
| Gaussian Naive Bayes | **0.9441** | **0.9436** |
| Random Forest | **0.9650** | **0.9646** |
| KNN (n=5) | **0.9720** | **0.9718** |

## HBA Feature Selection Results (Latest Run)

### 1. Selected Features: 5
> **Features**: `['area_worst', 'symmetry_mean', 'perimeter_mean', 'concave_points_mean', 'perimeter_worst']`
>
> Avg ReliefF: 0.1097 | Avg IG: 0.3645 | Avg Chi2: 23.0136

| Classifier | Accuracy | F1 Score |
| :--- | :--- | :--- |
| GNB | 0.9301 | 0.9291 |
| RF | 0.9441 | 0.9433 |
| KNN | 0.9301 | 0.9295 |

### 2. Selected Features: 10
> **Features**: `['concavity_se', 'compactness_worst', 'symmetry_mean', 'radius_se', 'symmetry_worst', 'symmetry_se', 'texture_se', 'radius_mean', 'concave_points_mean', 'concave_points_worst']`
>
> Avg ReliefF: 0.0644 | Avg IG: 0.1998 | Avg Chi2: 12.7910

| Classifier | Accuracy | F1 Score |
| :--- | :--- | :--- |
| GNB | 0.9441 | 0.9436 |
| RF | 0.9510 | 0.9505 |
| KNN | 0.9301 | 0.9291 |

### 3. Selected Features: 15
> **Features**: `['area_worst', 'smoothness_se', 'compactness_se', 'texture_mean', 'concavity_worst', 'concave_points_se', 'radius_worst', 'fractal_dimension_worst', 'perimeter_mean', 'texture_worst', 'concavity_se', 'fractal_dimension_mean', 'smoothness_mean', 'area_mean', 'radius_se']`
>
> Avg ReliefF: 0.0570 | Avg IG: 0.1898 | Avg Chi2: 10.4531

| Classifier | Accuracy | F1 Score |
| :--- | :--- | :--- |
| GNB | 0.9371 | 0.9356 |
| RF | 0.9580 | 0.9575 |
| KNN | 0.9650 | 0.9648 |

### 4. Selected Features: 20
> **Features**: `['concavity_worst', 'concave_points_mean', 'symmetry_se', 'texture_se', 'compactness_se', 'fractal_dimension_mean', 'radius_mean', 'compactness_worst', 'symmetry_mean', 'texture_worst', 'radius_se', 'perimeter_se', 'concave_points_worst', 'area_se', 'texture_mean', 'concavity_mean', 'radius_worst', 'fractal_dimension_se', 'perimeter_mean', 'area_worst']`
>
> Avg ReliefF: 0.0703 | Avg IG: 0.2327 | Avg Chi2: 14.6268

| Classifier | Accuracy | F1 Score |
| :--- | :--- | :--- |
| GNB | 0.9441 | 0.9433 |
| RF | **0.9650** | **0.9646** |
| KNN | 0.9650 | 0.9646 |

## Conclusion
- **Performance Parity:** With **20 features**, **Random Forest** achieved an accuracy of **0.9650**, exactly matching the baseline performance on all 30 features.
- **Efficient Feature Subset:** **KNN** reached **0.9650** accuracy with just **15 features**, showing that half of the features can be removed with almost no loss in performance (compared to 0.9720 baseline).
- **Consistently High GNB:** GNB performed very well even at low feature counts, reaching **0.9441** with **10 features**, which matches its baseline performance.
