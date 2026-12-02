from flask import Flask,jsonify,render_template,request
import pickle
import numpy as np
import pandas as pd 
from sklearn.preprocessing import StandardScaler


application = Flask(__name__)
app=application
# import ridge regressor and standard scaler 
ridge_model=pickle.load(open("models/ridge_regression.pkl","rb"))
standard_sclaer= pickle.load(open("models/scaler.pkl",'rb'))



@app.route("/")
def welcome():
    return render_template("index.html")
@app.route("/predict_data",methods=['GET','POST'])
def predict_datapoint():
    if request.method=="POST":
        Temperature=float(request.form.get("Temperature"))
        RH=float(request.form.get("RH"))
        WS=float(request.form.get("WS"))
        Rain=float(request.form.get("Rain"))
        FFMC=float(request.form.get("FFMC"))
        DMC=float(request.form.get("DMC"))
        ISI=float(request.form.get("ISI"))
        Classes=float(request.form.get("Classes"))
        Region=float(request.form.get("Region"))
        
    new_scaled=standard_sclaer.transform([[Temperature,RH,WS,Rain,FFMC,DMC,ISI,Classes,Region]])
    result=ridge_model.predict(new_scaled)
    return render_template("home.html",results=result[0])






if __name__=="__main__":
    app.run(debug=True,host="0.0.0.0")

