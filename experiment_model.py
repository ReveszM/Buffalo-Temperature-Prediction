# This file implements a simple model, and data-loading and model-evaluation
# The goal it to experiment before moving on to more robust and 
# complex models, data-loading, and evaluation

from math import pi, sin, cos

from data_load import load_data


def _create_dataloaders():
    data = load_data()

    data = _normalize_column(data, "maxtemp")
    data = _normalize_column(data, "avgtemp")
    data = _normalize_column(data, "mintemp")
    data = _normalize_column(data, "year")
    data = _sin_cos_encode_month(data)
    data = _sin_cos_encode_day(data)
    
    return None
    

    
def _normalize_column(data, column):
    cur_max = data[column].max()
    cur_min = data[column].min()
    difference = cur_max - cur_min
    new_name = column + "_normalized"
    data[new_name] = (data[column] - cur_min) / difference
    return data
    
def _sin_cos_encode_month(data):
    month_sin = []
    month_cos = []
    for i in range(len(data)):
        cur_month = data.iloc[i]["month"]
        month_sin.append(sin(2 * pi * cur_month/ 12))
        month_cos.append(cos(2 * pi * cur_month/ 12))
    data["month_sin"] = month_sin
    data["month_cos"] = month_cos
    return data
    
def _sin_cos_encode_day(data):
    month_lengths = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

    day_sin = []
    day_cos = []
    

    for i in range(len(data)):
        cur_year = data.iloc[i]["year"]
        if _is_leap_year(cur_year):
            month_lengths[2] = 29
        else:
            month_lengths[2] = 28
            
        cur_month = int(data.iloc[i]["month"])
        cur_month_length = month_lengths[cur_month]
        
        cur_day = data.iloc[i]["day"]
        
        day_sin.append(sin(2 * pi * cur_day / cur_month_length))
        day_cos.append(cos(2 * pi * cur_day / cur_month_length))
        
    data["day_sin"] = day_sin
    data["day_cos"] = day_cos
        
    return data
    
def _is_leap_year(year):
    if year % 4 != 0:
        return False
    else:
        if year % 100 != 0:
            return True
        else:
            if year % 400 != 0:
                return False
            else:
                return True
            