import pandas as pd

def load_data():
    data = pd.read_csv("data.csv", header = None,
        names = ["year", "month", "day", "maxtemp", "mintemp", "avgtemp"],
        index_col = ["year", "month", "day"])
    return data