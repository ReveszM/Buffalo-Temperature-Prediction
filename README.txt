The program is designed to work with weatherapi's (https://www.weatherapi.com/) business level subscription.
The api key should be copied into the "api_key.txt" file.
It is recommended that users change their api settings so that only the relevant fields are returned on each query.
The relevant fields are History Weather/Day/maxtemp_c, mintemp_c, and avgtemp_c. This can be done under "API Response Fields".
---- UPDATE what these are.

Training data can be fetched using data_fetch.fetch_data().
The data can be visualized using data_visualize.visualize_data().