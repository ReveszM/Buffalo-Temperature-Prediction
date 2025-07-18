import requests
import os
from datetime import date, timedelta
import csv
import pandas as pd

from api_key import get_api_key

_data_file_name = "data.csv"
_data_start_date = "01/01/2025" # month/day/year

# Format of each row the data file: 
# Year/Month/Day/attribute1/attribute2/attribute3/...

def fetch_data():
    data_file_exists = os.path.isfile(_data_file_name)
    
    if data_file_exists:
        fetch_start_date = _get_file_last_date()
    else:
        fetch_start_date = _data_start_date
        
    fetch_end_date = _get_yesterday_date()
    
    if fetch_end_date = fetch_start_date:
        # Data already up-to-date
        return
        
    

def _get_file_last_date():
    with open(_data_file_name, newline='') as csvfile:
        spamreader = csv.reader(csvfile)
        last_row = None
        for cur_row in spamreader:
            last_row = cur_row
            
    year = last_row[0]
    month = last_row[1]
    day = last_row[2]
    ret_string = "{0}/{1}/{2}".format(month, day, year)        
    return ret_string
    
def _get_yesterday_date():
    today = date.today()
    yesterday = today - timedelta(days = 1)                    
    ret_string = "{0}/{1}/{2}".format(yesterday.month,
                    yesterday.day, yesterday.year)
    return ret_string
    

def test():
    
    
    
    for i in pd.date_range(start='1/1/2018', end='1/08/2018'):
        print(i)
    
    api_key = get_api_key()
    
    start_date = "2025-02-01"
    end_date = "2025-01-29"
    
    base_url = "http://api.weatherapi.com/v1"
    api_method = "/history.json"
    full_url = base_url + api_method
    payload = {"key": api_key, 
        "q": "Buffalo", "dt": start_date}
    
    try:
        response = requests.get(full_url, params = payload)
    except Exception as e:
        print("API request failed")
        print(f"Exception: {e}")
        return
        
        
        
    return response.text