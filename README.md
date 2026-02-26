# King & Rook Endgame Classification (Machine Learning Project)

This project applies machine learning techniques to classify chess endgame outcomes using the positions of three pieces: the white king, white rook, and black king. The model predicts the expected game result under perfect play conditions. The implementation was done using the Weka environment and evaluated with multiple validation methods.

---

## Project Purpose
The goal of this project is to build a classification model capable of predicting chess endgame outcomes based on piece positions. The project demonstrates how AI techniques can analyze strategic board configurations and evaluate model performance using different testing strategies.

---

## Learning Objectives
- Understand how decision tree algorithms (J48) operate in classification tasks.  
- Explore how dataset imbalance affects model performance.  
- Compare evaluation methods: Use Training Set (UTS), Cross Validation (CV), and Percentage Split (PS).  
- Apply preprocessing techniques such as class balancing.

---

## Dataset Description
The dataset contains **28,056 chess positions**, each representing a scenario with:
- White King (column a–h, row 1–8)  
- White Rook (column a–h, row 1–8)  
- Black King (column a–h, row 1–8)  

The target class (*game*) includes outcomes such as:
- draw  
- zero  
- one  
- two  
- … up to fifteen  

The dataset is **highly imbalanced**, with some classes appearing thousands of times while others appear only a few dozen.

---

## Preprocessing
Before training:
- No missing values were found.  
- Attributes were nominal and unevenly distributed.  
- The class attribute (*game*) was extremely imbalanced.

To address this, the **ClassBalancer filter** in Weka was applied.  
This adjusts instance weights so all classes contribute equally during training without altering the actual data.

---

## Algorithm Used
The model uses the **J48 decision tree** classifier (Weka’s implementation of C4.5).

Parameters:
- Confidence factor: 0.25  
- Minimum instances per leaf: 2  

---

## Evaluation Results

### 1. Use Training Set (UTS)
- Accuracy: **~75%**
- Kappa: **0.735**
- Strong performance on frequent classes

### 2. Cross Validation (10-fold CV)
- Accuracy: **~56%**
- Kappa: **0.70**
- More realistic evaluation of generalization

### 3. Percentage Split (PS)
- Accuracy: **~53%**
- Kappa: **0.50**
- Confirms the difficulty of the multi-class problem

---

## Key Findings
- The dataset’s imbalance significantly affects model accuracy.  
- ClassBalancer improves fairness across classes.  
- J48 performs well on common classes but struggles with rare ones.  
- UTS gives the highest accuracy, while CV and PS provide more realistic performance estimates.

---

## Conclusion
This project demonstrates how machine learning can be applied to strategic game analysis. Despite the complexity of the multi-class classification problem, the J48 algorithm achieved reasonable performance. Future improvements may include:
- Using ensemble methods (Random Forest, AdaBoost)  
- Applying SMOTE or resampling  
- Testing additional algorithms for comparison  


