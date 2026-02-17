# Sampling Techniques on Imbalanced Credit Card Dataset

## Objective

The objective of this assignment is to study the effect of different sampling techniques on an imbalanced dataset and analyze how these techniques influence the performance of various machine learning models.

In real-world fraud detection systems, datasets are often highly imbalanced, meaning one class significantly outnumbers the other. This imbalance can cause machine learning models to become biased toward the majority class. The goal of this project is to balance the dataset using different sampling methods and evaluate their impact on model accuracy.


## Dataset

- Dataset: Credit Card Fraud Detection Dataset  
- Source: Provided GitHub link in assignment  
- Problem Type: Binary Classification (Fraud / Non-Fraud)  
- Class 0: Majority Class  
- Class 1: Minority Class  

The dataset is highly imbalanced and requires sampling techniques to improve model performance.


## Sampling Techniques Used

Five sampling techniques were implemented:

### Sampling1 – Random Undersampling  
Reduces the number of samples in the majority class to match the minority class.

### Sampling2 – Random Oversampling  
Duplicates samples from the minority class to balance the dataset.

### Sampling3 – SMOTE (Synthetic Minority Over-sampling Technique)  
Generates synthetic samples of the minority class instead of simply duplicating them.

### Sampling4 – RandomUnderSampler (Imbalanced-Learn Library)  
Library-based undersampling method.

### Sampling5 – RandomOverSampler (Imbalanced-Learn Library)  
Library-based oversampling method.


## Machine Learning Models Used

Five machine learning models were trained and evaluated:

| Model Code | Algorithm |
|------------|------------|
| M1 | Logistic Regression |
| M2 | Decision Tree |
| M3 | Random Forest |
| M4 | K-Nearest Neighbors (KNN) |
| M5 | Support Vector Machine (SVM) |


## Final Accuracy Table

| Model | Sampling1 | Sampling2 | Sampling3 | Sampling4 | Sampling5 |
|-------|------------|------------|------------|------------|------------|
| M1_Logistic | 0.50 | 0.9020 | 0.9314 | 0.50 | 0.9314 |
| M2_DecisionTree | 0.50 | 0.9967 | 0.9641 | 0.50 | 0.9902 |
| M3_RandomForest | 0.50 | 1.0000 | 0.9935 | 0.50 | 1.0000 |
| M4_KNN | 0.50 | 0.9837 | 0.8366 | 0.50 | 0.9837 |
| M5_SVM | 0.75 | 0.7451 | 0.6928 | 0.75 | 0.7353 |


## Best Performing Sampling Technique

Based on the experimental results:

- Sampling2 (Random Oversampling)
- Sampling5 (RandomOverSampler from imbalanced-learn)

performed best overall.

Observations:

- Random Forest achieved 100% accuracy with Sampling2 and Sampling5.
- Decision Tree achieved more than 99% accuracy with Sampling2 and Sampling5.
- KNN also performed extremely well with oversampling methods.
- Logistic Regression performed best with Sampling3 and Sampling5.
- SVM showed moderate performance across all sampling techniques.
- Undersampling methods (Sampling1 and Sampling4) resulted in lower accuracy due to loss of information from the majority class.


## Conclusion

This experiment demonstrates that handling imbalanced datasets is essential for improving classification performance.

Undersampling reduces dataset size and may lead to loss of valuable information, resulting in lower accuracy. Oversampling methods significantly improve performance by preserving dataset information and balancing class distribution.

Among the models tested, Random Forest and Decision Tree performed best. Overall, Sampling2 and Sampling5 were the most effective sampling techniques for this credit card fraud detection dataset.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn

## Author

Name:Amogh Singh
Assignment: Sampling Techniques
