# 🌧️ Rainfall Prediction Classifier

A machine learning web application that predicts whether it will rain tomorrow in Australia based on current weather conditions. Built with Flask and XGBoost, this classifier uses historical Australian weather data to make accurate rainfall predictions.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Technical Details](#technical-details)
- [Model Performance](#model-performance)

## 📊 Overview

This project implements a binary classification model that predicts tomorrow's rainfall (Yes/No) based on 20 weather-related features including temperature, humidity, wind speed, and pressure measurements. The model is trained on the Weather Australia dataset and deployed as a user-friendly web application using Flask.

**Target Variable:** RainTomorrow (Binary: Rain/No Rain)

**Locations Covered:** Melbourne, Melbourne Airport, Watsonia

## ✨ Features

- **Interactive Web Interface:** User-friendly form to input weather conditions
- **Real-time Predictions:** Get rainfall predictions instantly
- **Confidence Scoring:** View prediction confidence percentage
- **API Endpoint:** JSON-based API for programmatic access
- **Optimized Model:** XGBoost classifier with hyperparameter tuning
- **Responsive Design:** Mobile-friendly interface
- **Data Validation:** Comprehensive input validation

## 📁 Project Structure

```
Rainfall_Prediction_classifier/
├── app.py                          # Flask application and routes
├── model.py                        # Model training and evaluation script
├── requirements.txt                # Python dependencies
├── weatherAUS.csv                  # Training dataset
├── rainfall_prediction_model.pkl   # Trained model (generated)
├── confusion_matrix.png            # Evaluation visualization (generated)
├── README.md                       # This file
├── templates/
│   ├── index.html                  # Prediction form page
│   ├── result.html                 # Results display page
│   └── about.html                  # About page
└── static/
    └── style.css                   # Styling for web interface
```

## 📦 Requirements

- Python 3.7+
- scikit-learn
- pandas
- numpy
- xgboost
- Flask
- joblib
- matplotlib
- seaborn

## 🚀 Installation

### 1. Clone or download the project

```bash
cd Rainfall_Prediction_classifier
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows:**
```bash
venv\Scripts\activate
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the model (optional)

If you need to retrain the model:

```bash
python model.py
```

This will:
- Load the weather data from `weatherAUS.csv`
- Preprocess the data
- Train an XGBoost classifier with hyperparameter tuning
- Save the model to `rainfall_prediction_model.pkl`
- Generate a confusion matrix visualization

## 💻 Usage

### Running the Web Application

1. Make sure your virtual environment is activated
2. Run the Flask app:

```bash
python app.py
```

3. Open your browser and navigate to:
```
http://127.0.0.1:5000/
```

### Making Predictions

1. Fill in the weather data form with the following inputs:
   - **Temperature:** Minimum and maximum temperature in °C
   - **Precipitation & Evaporation:** Rainfall and evaporation in mm, sunshine hours
   - **Wind Conditions:** Wind gust speed, wind direction, and wind speed at 9am and 3pm
   - **Humidity:** Humidity percentages at 9am and 3pm
   - **Pressure:** Pressure readings at 9am and 3pm
   - **Cloud Cover:** Cloud coverage percentages at 9am and 3pm
   - **Location:** Select from Melbourne, Melbourne Airport, or Watsonia
   - **Wind Directions:** Select cardinal directions (N, NNE, NE, etc.)
   - **Rain Yesterday:** Indicate if it rained yesterday
   - **Season:** Select the current season

2. Click **Predict** to get the rainfall prediction with confidence score

### API Usage (JSON)

You can also use the API endpoint for programmatic access:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "MinTemp": 19.5,
    "MaxTemp": 25.3,
    "Rainfall": 10.5,
    ...
  }'
```

## 🔧 Technical Details

### Data Preprocessing

- **Numerical Features (14):** MinTemp, MaxTemp, Rainfall, Evaporation, Sunshine, WindGustSpeed, WindSpeed9am, WindSpeed3pm, Humidity9am, Humidity3pm, Pressure9am, Pressure3pm, Cloud9am, Cloud3pm
- **Categorical Features (6):** Location, WindGustDir, WindDir9am, WindDir3pm, RainYesterday, Season

### Feature Engineering

- **Date to Season Conversion:** Extracts season from date (Summer, Autumn, Winter, Spring)
- **Data Leakage Prevention:** RainToday renamed to RainYesterday to prevent future information leakage
- **Location Filtering:** Dataset filtered to 3 major locations (Melbourne, Melbourne Airport, Watsonia)

### Model Architecture

- **Algorithm:** XGBoost Classifier
- **Preprocessing Pipeline:**
  - Numerical features: StandardScaler
  - Categorical features: OneHotEncoder
- **Hyperparameter Tuning:** GridSearchCV with 5-fold Stratified Cross-Validation
- **Parameters Optimized:**
  - n_estimators: [50, 100]
  - max_depth: [3, 6, 9]
  - learning_rate: [0.1, 0.2]
  - subsample: [0.8, 1.0]

### Model Pipeline

```
Input Data
    ↓
[Preprocessing Pipeline]
├── Numerical Features → StandardScaler
└── Categorical Features → OneHotEncoder
    ↓
[XGBoost Classifier]
    ↓
[Prediction Output]
```

## 📈 Model Performance

The trained model performance metrics:

- **Cross-Validation Score:** Evaluated using 5-fold Stratified Cross-Validation
- **Test Set Accuracy:** Displayed after model training
- **Classification Metrics:** Precision, Recall, F1-Score per class
- **Confusion Matrix:** Visual representation saved as `confusion_matrix.png`

Run `python model.py` to see detailed performance metrics and confusion matrix visualization.

## 📝 Files Description

| File | Description |
|------|-------------|
| `app.py` | Flask application with routes for web interface and API |
| `model.py` | Data loading, preprocessing, model training, and evaluation |
| `requirements.txt` | All Python package dependencies |
| `weatherAUS.csv` | Raw weather dataset with historical data |
| `templates/index.html` | HTML form for user input |
| `templates/result.html` | Results display page |
| `templates/about.html` | Information page |
| `static/style.css` | Styling and layout |

## 🔍 Data Leakage Prevention

The model avoids data leakage by:
- Using only historical weather data available at prediction time
- Renaming `RainToday` to `RainYesterday` (yesterday's rain, not tomorrow's)
- Not including the target variable or future information in features

## 💡 Future Enhancements

- Add more locations to the prediction model
- Implement daily batch predictions
- Add weather charts and visualizations
- Implement user authentication for saved predictions
- Support for different seasons and geographical regions
- REST API documentation (Swagger/OpenAPI)
- Deployment to cloud platforms (AWS, Heroku, Azure)

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author
Aadhavan S ECE | AI | Computer Vision | Machine Learning | Edge AI Enthusiast

Created as a machine learning classification project for weather forecasting.

## 📧 Support

For issues, questions, or contributions, please feel free to open an issue or submit a pull request.

---

**Happy Predicting! 🌧️⛅**
