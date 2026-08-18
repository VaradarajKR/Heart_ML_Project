# Machine Learning Project

## Problem statement

This project implements multiple machine learning models and provides an application for testing and evaluating the models.
We are building various models to predict the chances of a patient having an heart disease  based on 12 different parameters.

## Dataset description 
CSV file contains below 12 differnt parameters

age
sex
chest pain type (4 values) --> 0-3, 0 being no pain and 3 being high pain.
resting blood pressure
serum cholestoral in mg/dl
fasting blood sugar > 120 mg/dl --> 0 if <= 120 1 if >120
resting electrocardiographic results (values 0,1,2)
maximum heart rate achieved
exercise induced angina
oldpeak = ST depression induced by exercise relative to rest
the slope of the peak exercise ST segment
number of major vessels (0-3) colored by flo
thal: 0 = normal; 1 = fixed defect; 2 = reversable defecturosopy

## Github Repository Link 
https://github.com/VaradarajKR/Heart_ML_Project/tree/main/model


## Comparison
                 Model  Accuracy       AUC  Precision    Recall        F1       MCC
0  Logistic Regression  0.814634  0.929905   0.763780  0.923810  0.836207   0.642240
1        Decision Tree  0.985366  0.985714   1.000000  0.971429  0.985507   0.971151
2                  KNN  0.697561  0.833524   0.712871  0.685714  0.699029   0.395639
3          Naive Bayes  0.829268  0.904286   0.807018  0.876190  0.840183   0.660163
4        Random Forest  1.000000  1.000000   1.000000  1.000000  1.000000   1.000000

     
   
## Observationbservations
ML Model Name 		  Observation about model performance 
Logistic Regression   Performs well, but not the strongest compared to tree‑based ensembles.
Decision Tree         Extremely high performance, but single trees can sometimes overfit — so this may be dataset‑specific.
kNN  				  Struggles on this dataset, likely due to sensitivity to scaling and neighborhood choice.
Naive Bayes  		  Performs consistently well, but not as strong as tree‑based methods.
Random Forest 		  Outstanding performance, clearly the best model here. Ensemble averaging eliminates overfitting and captures complex patterns

## Overall Winner for your dataset? 
Random Forest is the clear winner for this dataset — it achieved perfect scores across all metrics, showing robustness and generalization.

Decision Tree also performed extremely well, but Random Forest’s ensemble approach makes it more reliable and less prone to overfitting.