# app.py
from flask import Flask, render_template, request
import numpy as np
import pickle
import matplotlib.pyplot as plt
import os

app = Flask(__name__)
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get all 10 features from form
        features = [float(request.form.get(f'feature{i+1}')) for i in range(10)]
        final = np.array(features).reshape(1, -1)
        prediction = model.predict(final)[0]

        # Create a chart
        plt.figure(figsize=(5, 4))
        plt.bar(['Not Fraud', 'Fraud'], [1 - prediction, prediction], color=['green', 'red'])
        plt.title('Prediction Result')
        plt.ylabel('Probability')
        chart_path = os.path.join('static', 'result_chart.png')
        plt.savefig(chart_path)
        plt.close()

        result_text = "🚨 Fraudulent Transaction Detected!" if prediction == 1 else "✅ Transaction is Safe."
        return render_template('result.html', prediction=result_text, chart_url=chart_path)
    except Exception as e:
        return f"Error occurred: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True)
