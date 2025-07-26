from math import pi, sin, cos
from datetime import date


# Preprocesses the data
# Sine/Cosine encoding is used on day_of_year
# because temperature readings displays yearly cyclicality
def preprocess_data(data):
    data = _normalize_column(data, "maxtemp")
    data = _normalize_column(data, "avgtemp")
    data = _normalize_column(data, "mintemp")
    data = _normalize_column(data, "year")
    data = _add_day_of_year(data)
    data = _sin_cos_encode_day_of_year(data)
    
    return data

def _normalize_column(data, column):
    cur_max = data[column].max()
    cur_min = data[column].min()
    difference = cur_max - cur_min
    new_name = column + "_normalized"
    data[new_name] = (data[column] - cur_min) / difference
    return data

def _sin_cos_encode_day_of_year(data):
    day_sin = []
    day_cos = []
    
    for i in range(len(data)):
        cur_day_of_year = data["day_of_year"].iloc[i]
        cur_year = int(data["year"].iloc[i])
        # Similarly to below, make sure int is returned as int by Pandas
        cur_year_length = 366 if _is_leap_year(cur_year) else 365
        
        cur_day_sin = sin(2 * pi * cur_day_of_year / cur_year_length)
        cur_day_cos = cos(2 * pi * cur_day_of_year / cur_year_length)
        
        day_sin.append(cur_day_sin)
        day_cos.append(cur_day_cos)
        
    data["day_sin"] = day_sin
    data["day_cos"] = day_cos
    
    return data
    
def _add_day_of_year(data):
    day_of_years = []
    for i in range(len(data)):
        cur_year = int(data.iloc[i]["year"])
        cur_month = int(data.iloc[i]["month"])
        cur_day = int(data.iloc[i]["day"])
        # The year/month/day columns store are integers, and are stored as integers
        # Pandas just returns them as float
        
        cur_day_of_year = _calculate_day_of_year(cur_year, cur_month, cur_day)
        day_of_years.append(cur_day_of_year)
    data["day_of_year"] = day_of_years
    return data
    
def _calculate_day_of_year(year, month, day):
    cur_date = date(year, month, day)
    cur_date = cur_date.timetuple()
    return cur_date.tm_yday
    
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
            