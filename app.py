from fastapi import FastAPI
import pandas as pd

app = FastAPI()

@app.get("/data")
def get_data():
    df = pd.read_csv("data.csv")
    return df.to_dict(orient="records")