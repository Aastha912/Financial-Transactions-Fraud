## Project Overview
This project demonstrates an end-to-end **Machine Learning classification workflow**, starting from raw data to model evaluation and comparison.  
It is designed to showcase practical understanding of **data preprocessing, exploratory data analysis (EDA), feature engineering, handling class imbalance, model training, and performance evaluation**.

The notebook is suitable for beginners and intermediate learners who want to understand how a real-world ML pipeline is built.
## Objectives
- Clean and preprocess raw data
- Perform Exploratory Data Analysis (EDA)
- Prepare features and target variables
- Handle class imbalance effectively
- Train and compare multiple classification models
- Evaluate models using appropriate performance metrics
- Draw meaningful insights from results

## Project Structure

## Tools & Technologies Used
- **Programming Language:** Python  
- **Libraries:**
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - scikit-learn
  - imbalanced-learn (SMOTE)

## Machine Learning Workflow

### Data Loading
- Dataset loaded using `pandas`
- Initial inspection of shape, columns, and data types

### Data Cleaning & Preprocessing
- Handling missing values
- Encoding categorical variables
- Feature scaling using `StandardScaler`
- Removing unnecessary or redundant columns

### Exploratory Data Analysis (EDA)
- Distribution analysis
- Class imbalance visualization
- Correlation analysis
- Insights extracted using plots and statistics

### Feature Engineering
- Selection of relevant features
- Creation of a binary target variable
- Separation of features (`X`) and target (`y`)

### Train-Test Split
- Dataset split into training and testing sets
- Stratified split to preserve class distribution

### Handling Class Imbalance
- Applied **SMOTE (Synthetic Minority Over-sampling Technique)**
- Improved model learning for minority class

### Model Training
Trained and compared multiple classification models:
- Logistic Regression
- Decision Tree Classifier

### Model Evaluation
Models evaluated using:
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)
- ROC-AUC Score

## Results & Insights
- Comparison of model performance
- Analysis of trade-offs between precision and recall
- Identification of the best-performing model based on evaluation metrics
- Discussion on how class imbalance impacts model performance


