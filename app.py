from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# Load the trained model
model = joblib.load('rainfall_prediction_model.pkl')

# Define feature names and categories
numerical_features = ['MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine', 
                      'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm', 'Humidity9am', 
                      'Humidity3pm', 'Pressure9am', 'Pressure3pm', 'Cloud9am', 'Cloud3pm']

categorical_features = ['Location', 'WindGustDir', 'WindDir9am', 'WindDir3pm', 'RainYesterday', 'Season']

# Sample data for form dropdowns
LOCATIONS = ['Melbourne', 'MelbourneAirport', 'Watsonia']
WIND_DIRECTIONS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
RAIN_OPTIONS = ['No', 'Yes']
SEASONS = ['Summer', 'Autumn', 'Winter', 'Spring']

@app.route('/')
def index():
    """Render the prediction form"""
    return render_template('index.html', 
                         locations=LOCATIONS,
                         wind_directions=WIND_DIRECTIONS,
                         rain_options=RAIN_OPTIONS,
                         seasons=SEASONS)

@app.route('/predict', methods=['POST'])
def predict():
    """Make predictions based on user input"""
    try:
        # Get form data
        data = request.form
        
        # Prepare numerical features
        numerical_data = {
            'MinTemp': float(data.get('MinTemp', 0)),
            'MaxTemp': float(data.get('MaxTemp', 0)),
            'Rainfall': float(data.get('Rainfall', 0)),
            'Evaporation': float(data.get('Evaporation', 0)),
            'Sunshine': float(data.get('Sunshine', 0)),
            'WindGustSpeed': float(data.get('WindGustSpeed', 0)),
            'WindSpeed9am': float(data.get('WindSpeed9am', 0)),
            'WindSpeed3pm': float(data.get('WindSpeed3pm', 0)),
            'Humidity9am': float(data.get('Humidity9am', 0)),
            'Humidity3pm': float(data.get('Humidity3pm', 0)),
            'Pressure9am': float(data.get('Pressure9am', 0)),
            'Pressure3pm': float(data.get('Pressure3pm', 0)),
            'Cloud9am': float(data.get('Cloud9am', 0)),
            'Cloud3pm': float(data.get('Cloud3pm', 0))
        }
        
        # Prepare categorical features
        categorical_data = {
            'Location': data.get('Location', ''),
            'WindGustDir': data.get('WindGustDir', ''),
            'WindDir9am': data.get('WindDir9am', ''),
            'WindDir3pm': data.get('WindDir3pm', ''),
            'RainYesterday': data.get('RainYesterday', ''),
            'Season': data.get('Season', '')
        }
        
        # Create DataFrame in the correct order
        input_data = pd.DataFrame({
            **numerical_data,
            **categorical_data
        }, index=[0])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        # Convert prediction to label
        prediction_label = 'Rain Tomorrow' if prediction == 1 else 'No Rain Tomorrow'
        confidence = max(prediction_proba) * 100
        
        return render_template('result.html',
                             prediction=prediction_label,
                             confidence=f'{confidence:.2f}',
                             input_data=data)
    
    except Exception as e:
        return render_template('result.html',
                             error=f'Error making prediction: {str(e)}')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions (JSON)"""
    try:
        data = request.get_json()
        
        # Prepare the input data
        input_data = pd.DataFrame({
            'MinTemp': [data.get('MinTemp', 0)],
            'MaxTemp': [data.get('MaxTemp', 0)],
            'Rainfall': [data.get('Rainfall', 0)],
            'Evaporation': [data.get('Evaporation', 0)],
            'Sunshine': [data.get('Sunshine', 0)],
            'WindGustSpeed': [data.get('WindGustSpeed', 0)],
            'WindSpeed9am': [data.get('WindSpeed9am', 0)],
            'WindSpeed3pm': [data.get('WindSpeed3pm', 0)],
            'Humidity9am': [data.get('Humidity9am', 0)],
            'Humidity3pm': [data.get('Humidity3pm', 0)],
            'Pressure9am': [data.get('Pressure9am', 0)],
            'Pressure3pm': [data.get('Pressure3pm', 0)],
            'Cloud9am': [data.get('Cloud9am', 0)],
            'Cloud3pm': [data.get('Cloud3pm', 0)],
            'Location': [data.get('Location', '')],
            'WindGustDir': [data.get('WindGustDir', '')],
            'WindDir9am': [data.get('WindDir9am', '')],
            'WindDir3pm': [data.get('WindDir3pm', '')],
            'RainYesterday': [data.get('RainYesterday', '')],
            'Season': [data.get('Season', '')]
        })
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        return jsonify({
            'prediction': 'Rain' if prediction == 1 else 'No Rain',
            'confidence': float(max(prediction_proba)) * 100,
            'probability_no_rain': float(prediction_proba[0]) * 100,
            'probability_rain': float(prediction_proba[1]) * 100
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
