import torch
from model import NeuralNetwork
from predict_processing import Predict
model = NeuralNetwork(14,12,1,0.2)
model.load_state_dict(torch.load("housing_model.pth"))
model.eval()

class PredictSample:
    def predict_total(predict_values):
        
        pre_price = Predict(predict_values)
        columns , training_scale =  pre_price.category_to_binary()
        min_value = training_scale['price']['min']
        max_value = training_scale['price']['max']
        target = columns[0]
        features = columns[1:]

        with torch.no_grad():
            features = torch.tensor([features], dtype=torch.float32)
            target = torch.tensor(target, dtype=torch.float32)
            y_predict = model(features)
            # y_predict = y_predict.unsqueeze(1)
            predicted_total = y_predict*(max_value-min_value) + min_value
            target_total = target*(max_value-min_value) + min_value
        return predicted_total.item(), target_total.item()

#sample= [9681000,6000,4,3,2,'yes','yes','yes','yes','no',2,'no','semi-furnished']
#sample=[3465000,2145,3,1,3,'yes','no','no','no','no',0,'yes','furnished']
#predict_total(sample)

