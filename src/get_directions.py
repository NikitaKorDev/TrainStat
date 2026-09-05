import requests
import json

def get_tube_line_directions():
    """
    Fetches all London Underground lines from the TfL Unified API and returns 
    a dictionary containing their inbound and outbound route details (such as 
    origins, destinations, and stop sequences).
    """
    base_url = "https://api.tfl.gov.uk"
    mode_url = f"{base_url}/Line/mode/tube"
    
    # Optional: If you hit rate limits, you can append your TfL app key:
    # params = {"app_key": "YOUR_TFL_API_KEY"}
    params = {}

    try:
        response = requests.get(mode_url, params=params)
        response.raise_for_status()
        tube_lines = response.json()
    except requests.exceptions.RequestException as e:
        print(f"Failed to fetch tube lines: {e}")
        return []

    network_directions = []

    for line in tube_lines:
        line_id = line.get("id")
        line_name = line.get("name")
        
        line_data = {
            "line_id": line_id,
            "line_name": line_name,
            "directions": {}
        }

        # TfL uses 'inbound' and 'outbound' standard direction keys for route sequences
        for direction in ["inbound", "outbound"]:
            seq_url = f"{base_url}/Line/{line_id}/Route/sequence/{direction}"
            
            try:
                seq_response = requests.get(seq_url, params=params)
                if seq_response.status_code == 200:
                    seq_json = seq_response.json()
                    
                    # Extract main directional metadata
                    origin = seq_json.get("originationName")
                    destination = seq_json.get("destinationName")
                    
                    # Extract ordered stop names for this direction
                    stops = []
                    for sequence in seq_json.get("stopPointSequences", []):
                        for stop in sequence.get("stopPoint", []):
                            stops.append(stop.get("name"))

                    line_data["directions"][direction] = {
                        "origin": origin,
                        "destination": destination,
                        "stops": stops
                    }
                else:
                    line_data["directions"][direction] = {
                        "error": f"HTTP {seq_response.status_code}"
                    }
            except requests.exceptions.RequestException as err:
                line_data["directions"][direction] = {"error": str(err)}

        network_directions.append(line_data)

    return network_directions

if __name__ == "__main__":
    print("Fetching Tube line directions from TfL API...")
    results = get_tube_line_directions()
    
    # Print a pretty-printed JSON sample of the first line (e.g., Bakerloo)
    if results:
        with open('direcitons.json', 'w', encoding='utf-8') as file:
            json.dump(results, file, indent=4)