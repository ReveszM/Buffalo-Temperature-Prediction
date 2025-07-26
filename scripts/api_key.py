import requests


# Returns the api_key, or None if
# an error was encountered
# Sends a test request to the API
def get_api_key():
    api_key = _read_api_key()
    if _test_api_and_key(api_key):
        return api_key
    else:
        return None

def _test_api_and_key(api_key):
    base_url = "http://api.weatherapi.com/v1"
    api_method = "/current.json"
    full_url = base_url + api_method
    payload = {"key": api_key, "q": "Buffalo"}
    
    try:
        response = requests.get(full_url, params = payload)
    except Exception as e:
        print("API could not be accessed with given key.")
        print(f"Exception: {e}")
        return False
        
    # Based on testing, no other status code 
    # is returned on correct execution
    if response.status_code != 200:
        print("API returned incorrect status code with given key.")
        print(f"Status code: {response.status_code}")
        return False
        
    try:
        response.json()
    except Exception as e:
        print("Decoding response as JSON failed on test API request.")
        print(f"Exception: {e}")
        return False
       
    return True

def _read_api_key():
    api_key = ""
    file = None
    
    try:
        file = open("../api_key.txt", "r")
        api_key = file.readline()
    except Exception as e:
        print("Could not read api key.")
        print(f"Exception: {e}")
    finally:
        if file != None:
            file.close()
        api_key = api_key.strip()
        return api_key