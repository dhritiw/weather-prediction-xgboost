# Weather Prediction using XGBoost

## Project Overview

This project develops a machine learning model to predict weather conditions using the XGBoost algorithm. The aim is to demonstrate a complete supervised machine learning workflow, from data generation and preprocessing to model optimisation and evaluation.

The project uses a synthetic weather dataset designed to reflect common meteorological variables such as temperature, humidity, pressure, wind speed, cloud cover and rainfall. XGBoost is used to predict whether rain is likely, and Grid Search Cross Validation is applied to improve model performance through hyperparameter tuning.

## Repository Name

Recommended GitHub repository name:

```text
weather-prediction-xgboost
```

## Objective

The main objective of this project is to:

- Build a weather prediction model using XGBoost
- Predict whether rainfall is likely based on weather-related features
- Improve model performance using Grid Search CV
- Evaluate model performance using classification metrics
- Interpret the most important weather variables influencing predictions

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Jupyter Notebook

## Project Structure

```text
weather-prediction-xgboost/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── weather_prediction_xgboost.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   └── evaluation.py
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   ├── model_metrics.txt
│   └── synthetic_weather_data.csv
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Machine Learning Workflow

The project follows a structured machine learning workflow:

1. Generate or load weather data
2. Explore and clean the dataset
3. Split the dataset into training and testing sets
4. Train an initial XGBoost model
5. Optimise model performance using Grid Search CV
6. Evaluate the best model using accuracy, precision, recall, F1-score and ROC-AUC
7. Visualise confusion matrix, ROC curve and feature importance

## Features Used

The model uses the following weather-related features:

- Temperature
- Humidity
- Atmospheric pressure
- Wind speed
- Cloud cover
- Previous day rainfall
- Visibility
- Month
- Seasonality indicators

## Model Used

The main model used in this project is **XGBoost Classifier**, which is well suited for structured/tabular data and is widely used in predictive modelling tasks because of its high performance and ability to capture non-linear relationships.

## Hyperparameter Optimisation

Grid Search Cross Validation is used to identify the best combination of model parameters. Parameters tuned include:

- `n_estimators`
- `max_depth`
- `learning_rate`
- `subsample`
- `colsample_bytree`

## Results

The model produces the following outputs:

- Classification report
- Accuracy score
- ROC-AUC score
- Confusion matrix
- ROC curve
- Feature importance chart

These outputs are saved in the `outputs/` folder.

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/your-username/weather-prediction-xgboost.git
```

2. Navigate to the project folder:

```bash
cd weather-prediction-xgboost
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the training script:

```bash
python src/model_training.py
```

5. Open the notebook:

```bash
jupyter notebook notebooks/weather_prediction_xgboost.ipynb
```

## Key Learnings

This project demonstrates:

- End-to-end machine learning workflow development
- Weather-related feature engineering
- XGBoost model training
- Hyperparameter tuning using Grid Search CV
- Classification model evaluation
- Visual interpretation of model outputs

## Future Improvements

Potential improvements include:

- Using real historical weather data from an API or open data source
- Predicting temperature or rainfall amount as a regression problem
- Adding time-series features such as lag variables and rolling averages
- Comparing XGBoost with Random Forest, LightGBM and Logistic Regression
- Deploying the model using Streamlit

## Author

Dhriti  
MSc Management, Imperial College London  
BE Information Science and Engineering  
Founder, Wooziee
