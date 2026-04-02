import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import joblib

# Load the Dataset 
rainfall_data = pd.read_csv("weatherAUS.csv")

rainfall_data = rainfall_data.dropna()

# data  leakage 
rainfall_data = rainfall_data.rename(columns={'RainToday': 'RainYesterday' , 'RainTomorrow': 'RainToday'})   
rainfall_data = rainfall_data[rainfall_data.Location.isin(['Melbourne','MelbourneAirport','Watsonia',])]

def date_to_season(date):
    month = date.month
    if (month == 12) or (month == 1) or (month == 2):
        return 'Summer'
    elif (month == 3) or (month == 4) or (month == 5):
        return 'Autumn'
    elif (month == 6) or (month == 7) or (month == 8):
        return 'Winter'
    elif (month == 9) or (month == 10) or (month == 11):
        return 'Spring'
    
rainfall_data['Date'] = pd.to_datetime(rainfall_data['Date'])
rainfall_data['Season'] = rainfall_data['Date'].apply(date_to_season)
rainfall_data = rainfall_data.drop(columns=['Date'])

# Define features and target variable
X = rainfall_data.drop(columns=['RainToday'])
y = rainfall_data['RainToday'].map({'No': 0, 'Yes': 1})

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the preprocessing steps for numerical and categorical features
numerical_features = ['MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine', 'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm', 'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm', 'Cloud9am', 'Cloud3pm']
categorical_features = ['Location', 'WindGustDir', 'WindDir9am', 'WindDir3pm', 'RainYesterday', 'Season']

# Scale the numeric features
numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])

# One-hot encode the categoricals 
categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))]) 

# Combine the preprocessing steps
preprocessor = ColumnTransformer(transformers=[('num', numeric_transformer, numerical_features), ('cat', categorical_transformer, categorical_features)])   

# Create a pipeline that combines the preprocessor with a XGBoost Classifier
Pipeline = Pipeline(steps=[('preprocessor',preprocessor), ('classifier', XGBClassifier(random_state=42))])

param_grid = {
    'classifier__n_estimators': [50, 100],
    'classifier__max_depth': [3, 6, 9],
    'classifier__learning_rate': [0.1, 0.2],
    'classifier__subsample': [0.8, 1.0]
}

cv = StratifiedKFold(n_splits=5, shuffle=True)
grid_search = GridSearchCV(estimator=Pipeline, param_grid=param_grid, cv=cv, n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train)   

print("\nBest parameters found: ", grid_search.best_params_)
print("Best cross-validation score: {:.2f}".format(grid_search.best_score_))

test_score = grid_search.score(X_test, y_test)
print("Test set score: {:.2f}".format(test_score))

y_pred = grid_search.predict(X_test)

print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nSeaborn Heatmap of Confusion Matrix:")
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
print("Confusion matrix plot saved as 'confusion_matrix.png'")


# Save the model
joblib.dump(grid_search.best_estimator_, 'rainfall_prediction_model.pkl')      








