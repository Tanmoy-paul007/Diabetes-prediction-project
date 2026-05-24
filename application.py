from flask import Flask,request,render_template
import pickle
import numpy as np

app = Flask(__name__)

scaler = pickle.load(open('StandardScaler.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/home')
def home():
    return render_template('home.html')


@app.route('/predictdata',methods=['POST'])
def predict_datapoint():

    Pregnancies = int(request.form.get('Pregnancies'))
    Glucose = int(request.form.get('Glucose'))
    BloodPressure = int(request.form.get('BloodPressure'))
    SkinThickness = int(request.form.get('SkinThickness'))
    Insulin = int(request.form.get('Insulin'))
    BMI = float(request.form.get('BMI'))
    DiabetesPedigreeFunction = float(request.form.get('DiabetesPedigreeFunction'))
    Age = int(request.form.get('Age'))

    new_data = scaler.transform([[Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age]])

    predict = model.predict(new_data)

    if predict[0] == 1:
        result = "Diabetic"
    else:
        result = "Non-Diabetic"

    return render_template('prediction.html',result=result)


if __name__ == "__main__":
    app.run(debug=True)