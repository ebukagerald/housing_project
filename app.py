from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
from model import NeuralNetwork
from data_preprocessing import DatasetProcess
from predict import PredictSample

app = Flask(__name__)
CORS(app)
print("loading model...")

model = NeuralNetwork(14,12,1,0.2)
model.load_state_dict(torch.load("housing_model.pth", map_location='cpu', weights_only=False))
model.eval()

print("Model Loaded...")

@app.route('/')
def home():
    return {'Message':'Housing Price Prediction API','endpoints':{'/predict':'POST - send house features to predict price','/health':'Check if API is alive'}}

@app.route('/health')
def health():
    return {'Status':'Alive','Model loaded':'True'}

@app.route('/predict',methods=['POST'])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({'error':'No data provided'}),400
        features = [0,data.get('area',0),data.get('bedrooms',0),data.get('bathrooms',0),data.get('stories',0),data.get('mainroad','no'),data.get('guestroom','no'),data.get('basement','no'),data.get('hotwaterheating','no'),data.get('airconditioning','no'),data.get('parking',0),data.get('prefarea','no'),data.get('furnishingstatus','unfurnished')]
        predicted_value, target_value = PredictSample.predict_total(features)

        return jsonify({'Success':'True','Predicted Price':round(predicted_value,2)})

    except Exception as e :
       return jsonify({'Success':'False','Error':str(e)}),500 
    
if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 API Starting...")
    print("="*50)
    print(f"📍 Local URL: http://127.0.0.1:5000")
    print(f"📍 Predict endpoint: http://127.0.0.1:5000/predict")
    print("\nPress CTRL+C to stop")
    print("="*50 + "\n")

app.run(debug=True, host='127.0.0.1', port=5000)
