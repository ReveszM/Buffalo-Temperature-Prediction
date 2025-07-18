import requests
import os
import csv
from datetime import date, timedelta

from api_key import get_api_key

_data_file_name = "data.csv"
_data_start_date = date(2025, 1, 1) # year/month/day

# Format of each row in the data file: 
# Year/Month/Day/MaxTemp/MinTemp/AvgTemp

# If the data file doesn't exist, creates it and fetches all
# data from _data_start_date to yesterday
# If the data file exists, it updates it by fetching all new data
# up until yesterday
def fetch_data():
    data_file_exists = os.path.isfile(_data_file_name)
    
    if data_file_exists:
        file_last_date = _get_file_last_date()
        fetch_start_date = file_last_date + timedelta(days = 1)
    else:
        fetch_start_date = _data_start_date
        
    fetch_end_date = _get_yesterday_date()
    
    if not fetch_end_date >= fetch_start_date:
        return
        
    with open(_data_file_name, 'a', newline='') as csvfile:
        spamwriter = csv.writer(csvfile)
        
        api_key = get_api_key()
        
        cur_date = fetch_start_date
        while cur_date <= fetch_end_date:
            if cur_date.month == 1 and cur_date.day == 1:
                print("Fetching {0}/{1}...".format(cur_date.year, cur_date.month)
            
            date_to_write = [cur_date.year, cur_date.month, cur_date.day]
            api_data_to_write = _get_data_from_api(api_key, cur_date)
            all_data_to_write = date_to_write + api_data_to_write
            spamwriter.writerow(all_data_to_write)
            
            cur_date += timedelta(days = 1)
    print("Finished fetching data.")

def _get_file_last_date():
    with open(_data_file_name, newline='') as csvfile:
        spamreader = csv.reader(csvfile)
        last_row = None
        for cur_row in spamreader:
            last_row = cur_row
            
    year = int(last_row[0])
    month = int(last_row[1])
    day = int(last_row[2])        
    return date(year, month, day)
    
def _get_yesterday_date():
    today = date.today()
    yesterday = today - timedelta(days = 1)                    
    return yesterday
    
def _get_data_from_api(api_key, query_date):    
    year_str = str(query_date.year)
    month_str = str(query_date.month).zfill(2)
    day_str = str(query_date.day).zfill(2)
    date_str = "{0}-{1}-{2}".format(year_str, month_str, day_str)
    
    base_url = "http://api.weatherapi.com/v1"
    api_method = "/history.json"
    full_url = base_url + api_method
    payload = {"key": api_key, 
        "q": "Buffalo", "dt": date_str}
    
    response = requests.get(full_url, params = payload)
    request_data = response.json()
    
    maxtemp = request_data["forecast"]["forecastday"][0]["day"]["maxtemp_c"]
    mintemp = request_data["forecast"]["forecastday"][0]["day"]["mintemp_c"]
    avgtemp = request_data["forecast"]["forecastday"][0]["day"]["avgtemp_c"]
    
    return [maxtemp, mintemp, avgtemp]