
# Buffalo-Temperature-Prediction

## Goals

The goal of this project was to train simple RNNs and LSTMs to predict the temperature in Buffalo, NY. The models take a sequence of daily maximum, minimum, and average temperatures and predict the maximum, minimum, and average temperature of the upcoming day.

## Implementation

Historic daily temperature values were fetched from [weatherapi](https://www.weatherapi.com/). The years in which the temperature readings were recorded were normalized. The day of the year on which the readings were taken were sine/cosine encoded to preserve cyclicality.

Every model takes a sequence of (year_normalized, day_of_year_sin, day_of_year_cos, maxtemp_normalized, avgtemp_normalized, mintemp_normalized) tuples as input. This input then passes through fully connected layers and RNN/LSTM cells. The cell type, and the optimal values for the length of the input sequence, the number of recurrent layers, the size of the hidden states, and the l2 penalty used in training were determined through grid search.

Each model was trained for a maximum of 200 epochs using the Adam optimizer and l2 regularization. The learning rate was dynamically updated. Early stoppage was also used. The mean squared error loss function was used in training to better capture the frequent, sudden upswings and downswings characteristic of Buffalo's temperature. For evaluation, I used mean absolut error for increased interpretability. To mimic real-life use cases as best as possible, rolling origin evaluation was used. A naive baseline was also established, where the prior day's temperature readings were used as forecasts.

The project used Python, primarily the PyTorch, Pandas, and Matplotlib libraries. All code can be found in the "scripts" directory.

## Execute Training

Even though the project contains all evaluation statistics and model weights for every model, training can also be repeated.

The program is designed to work with [weatherapi](https://www.weatherapi.com/)'s business level subscription.
The user's api key should be copied into the "api_key.txt" file.
It is recommended that users change their api settings so that only the relevant fields are returned on each query. These include History Weather/Day/maxtemp_c, mintemp_c, and avgtemp_c. This can be done under "API Response Fields" on weatherapi's [website]((https://www.weatherapi.com/)).

Python sripts are stored in the "scripts" directory.  
All data can be fetched using data_fetch.fetch_data().  
Data can be visualized using data_visualize.visualize_data(). This command creates the "data_visualization_plots" folder.  
To repeat training, the "summary.csv" file needs to be deleted or renamed as this is used to keep track of the models that have already been trained. Once this is done, grid search can be executed with grid_search.run(). Training can be interrupted and then restarted using the same command.  
"summary_analysis.xlsx" and the "best_model" directory need to be updated manually.

## Results

The "data_visualization_plots" folder contains statistics and plots about the training data. It shows clear yearly cyclicality in all 3 features and also in the daily temperature range (difference between maxtemp and mintemp). The "models" folder contains one folder for each model that was trained during grid search. These folders in turn contain the model's weights, and plots that visualize the model's performance. The "summary.csv" file contains information on the structure and performance of each model. This information is processed to find the best model in "summary_analysis.xlsx".

The best performing model achieved an average mean absolute error of 2.289 across all three features it predicts. It uses a stacked LSTM architecture with 2 LSTM cells and a hidden state size of 64. It's L2 penalty was 0.0001 and it's input sequence has a length of 10. The model and its related graphs can be found in the "best_model" directory. We can see that the model converged without overtraining. The model's performance does not seem to show cyclicality. This is, however, hard to judge because of the length of the test period. The following table contains a more detailed breakdown of the model's performance:

| Output | MAE | % Improvement Over Naive Baseline |
|:-------------:|:-------------:|:-------------:|
| maxtemp | 2.808752298 | 6.330239186 |
| avgtemp | 2.072787523 | 11.88682845 |
| mintemp | 1.985930443 | 21.44529344 |
