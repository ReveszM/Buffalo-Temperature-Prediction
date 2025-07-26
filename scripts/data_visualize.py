import math
import os
import pandas as pd
import matplotlib.pyplot as plt

from data_load import load_data

_directory = "../data_visualization_plots"

# The following function creates a txt file
# with basic statistics and the following figures:
# - Plots maxtemp, mintemp, and avgtemp over the entire data 
#   timeframe
# - Plots maxtemp, mintemp, and avgtemp for a selected year
#   or the last full year
# - Plots maxtemp, mintemp, and avgtemp averages over 
#   the years in the dataset for each day of the year
# - Plots the temperature range for each day of the dataset
# - Plots the temperature range average over the years in the
#   dataset for each day of the year
# - Plots the distribution of maxtemp, mintemp, and avgtemp values
# All files are saved to "_directory"

def visualize_data(year = None):
    data = load_data()
    
    _create_directory()
    _write_statistics(data)
    
    
    data["date"] = pd.to_datetime(data[["year", "month", "day"]]) # Column we can use as x axis in visualizations
    data["dayofyear"] = data["date"].dt.dayofyear
    data["range"] = data["maxtemp"] - data["mintemp"]
        
    _visualize_entire_timeframe(data)
    if year == None:
        year = _get_last_full_year(data)
    _visualize_one_full_year(data, year)
    _visualize_yearly_temperature_pattern(data)
    
    _visualize_daily_range(data)
    _visualize_yearly_range_pattern(data)
    
    _visualize_temperature_distribution(data)
    
    print("Finished creating figures.")
    
def _create_directory():
    try:
        os.mkdir(_directory)
    except FileExistsError:
        pass # it is not a problem for us if the directory already exists
    
def _write_statistics(data):
    with open(_directory + "/statistics.txt", "w") as file:
        file.write("The Dataset: " + "\n")
        file.write(str(data) + "\n\n")
        file.write("Basic Information: " + "\n")
        data.info(buf = file)
        file.write("\n\n")
        file.write("Basic Statistics:" + "\n")
        file.write(str(data.describe()) + "\n\n")
    
def _visualize_entire_timeframe(data):
    fig, ax = plt.subplots(figsize = (16, 6))
    ax.plot(data["date"], data["maxtemp"], 
        label = "maxtemp", color = "red")
    ax.plot(data["date"], data["avgtemp"], 
        label = "avgtemp", color = "orange")
    ax.plot(data["date"], data["mintemp"], 
        label = "mintemp", color = "blue")
    ax.legend()
    
    
    start_date = data["date"].iloc[0]
    end_date = data["date"].iloc[len(data["date"]) - 1]
    x_ticks = pd.date_range(start = start_date,
        end = end_date, freq = "6MS")
    ax.set_xticks(x_ticks)
    ax.tick_params(axis = "x", labelrotation = 60)
    ax.set_xlim(start_date, end_date)
    
    ax.set_title("Daily Temperatures (Entire Timeframe)", size = "20")
    ax.set_ylabel("Temperature (C)", size = "15")
    ax.set_xlabel("Date", size = "15")
    
    fig.tight_layout()
    fig.savefig(_directory + "/entire_timeframe_temperature")
    plt.close(fig)
    
    
def _get_last_full_year(data):
    i = len(data) - 1
    while data.iloc[i]["month"] != 12 or data.iloc[i]["day"] != 31:
        i = i - data.iloc[i]["day"] # Jump to end of last month
    return data.iloc[i]["year"]
    
    
def _visualize_one_full_year(data, year):
    year_data = data[data["year"] == year]
    
    fig, ax = plt.subplots(figsize = (16, 6))
    ax.plot(year_data["date"], year_data["maxtemp"], 
        label = "maxtemp", color = "red")
    ax.plot(year_data["date"], year_data["avgtemp"], 
        label = "avgtemp", color = "orange")
    ax.plot(year_data["date"], year_data["mintemp"], 
        label = "mintemp", color = "blue")
    ax.legend()
    
    
    start_date = year_data["date"].iloc[0]
    end_date = year_data["date"].iloc[len(year_data["date"]) - 1]
    x_ticks = pd.date_range(start = start_date,
        end = end_date, freq = "1SMS")
    ax.set_xticks(x_ticks)
    ax.tick_params(axis = "x", labelrotation = 60)
    ax.set_xlim(start_date, end_date)
    
    ax.set_title("Daily Temperatures in {0}".format(year), size = "20")
    ax.set_ylabel("Temperature (C)", size = "15")
    ax.set_xlabel("Date", size = "15")
    
    fig.tight_layout()
    fig.savefig(_directory + "/year_{0}".format(year))
    plt.close(fig)
    
def _visualize_yearly_temperature_pattern(data):
    daily_averages = data.groupby(["dayofyear"])[["mintemp", "avgtemp", "maxtemp"]].mean()
    
    fig, ax = plt.subplots(figsize = (16, 6))
    ax.plot(daily_averages.index, daily_averages["maxtemp"], 
        label = "maxtemp", color = "red")
    ax.plot(daily_averages.index, daily_averages["avgtemp"], 
        label = "avgtemp", color = "orange")
    ax.plot(daily_averages.index, daily_averages["mintemp"], 
        label = "mintemp", color = "blue")
    ax.legend()
    
    
    start = min(daily_averages.index)
    end = max(daily_averages.index)
    x_ticks = list(range(start, end + 1, 14))
    ax.set_xticks(x_ticks)
    ax.set_xlim(start, end)
    
    ax.set_title("Yearly Pattern", size = "20")
    ax.set_ylabel("Average Temperature (C)", size = "15")
    ax.set_xlabel("Day of Year", size = "15")
    
    fig.tight_layout()
    fig.savefig(_directory + "/yearly_pattern_temperature")
    plt.close(fig)
    
def _visualize_daily_range(data):   
    fig, ax = plt.subplots(figsize = (16, 6))
    ax.plot(data["date"], data["range"], 
        label = "range", color = "grey")
    ax.legend()
    
    
    start_date = data["date"].iloc[0]
    end_date = data["date"].iloc[len(data["date"]) - 1]
    x_ticks = pd.date_range(start = start_date,
        end = end_date, freq = "6MS")
    ax.set_xticks(x_ticks)
    ax.tick_params(axis = "x", labelrotation = 60)
    ax.set_xlim(start_date, end_date)
    
    ax.set_title("Daily Temperature Range (Entire Timeframe)", size = "20")
    ax.set_ylabel("Temperature Range(C)", size = "15")
    ax.set_xlabel("Date", size = "15")
    
    fig.tight_layout()
    fig.savefig(_directory + "/entire_timeframe_range")
    plt.close(fig)
    
def _visualize_yearly_range_pattern(data):
    daily_average_range = data.groupby(["dayofyear"])["range"].mean()
    
    fig, ax = plt.subplots(figsize = (16, 6))
    ax.plot(daily_average_range.index, 
        daily_average_range, 
        label = "range", color = "grey")
    ax.legend()
    
    
    start = min(daily_average_range.index)
    end = max(daily_average_range.index)
    x_ticks = list(range(start, end + 1, 14))
    ax.set_xticks(x_ticks)
    ax.set_xlim(start, end)
    
    ax.set_title("Yearly Range Pattern", size = "20")
    ax.set_ylabel("Average Temperature Range(C)", size = "15")
    ax.set_xlabel("Day of Year", size = "15")
    
    fig.tight_layout()
    fig.savefig(_directory + "/yearly_pattern_range")
    plt.close(fig)
    
def _visualize_temperature_distribution(data):
    columns = ["maxtemp", "avgtemp", "mintemp"]
    
    fig, axes = plt.subplots(nrows = 3,figsize = (16, 3 * 6))
    
    for i in range(0, 3):
        column = columns[i]
        cur_min = math.floor(data[column].min())
        cur_max = math.ceil(data[column].max())
        bins = list(range(cur_min, cur_max + 1, 1))
        
        axes[i].hist(data[column], bins = bins)
        axes[i].set_xlim(cur_min, cur_max)
        
        axes[i].set_title("Distribution of " + column, size = "20")
        axes[i].set_ylabel("Count", size = "15")
        axes[i].set_xlabel("Temperature (C)", size = "15")
        
    fig.tight_layout()
    fig.savefig(_directory + "/distribution_temperature")
    plt.close(fig)