import pandas as pd

# Returns a pandas dataframe containing the information from data.csv
def load_data():
    data = pd.read_csv("../data.csv", header = None,
        names = ["year", "month", "day", "maxtemp", "mintemp", "avgtemp"])
    return data
    