import datetime
import json
import requests

STATION_ID = "940GZZLUOXC"  # Oxford Circus Underground Station
TFL_API_URL = f"https://api.tfl.gov.uk/StopPoint/{STATION_ID}/Arrivals"


def fetch_live_arrivals(station_id: str) -> list:
    """Fetch raw arrival data from TfL REST API."""
    try:
        response = requests.get(TFL_API_URL, timeout=10)
        response.raise_for_status()
        with open("raw_arrivals.json", "w", encoding="utf-8") as file:
            json.dump(response.json(), file, indent=2)
        return response.json()
    except requests.exceptions.RequestException as error:
        print(f"Failed to fetch data: {error}")
        return []


def build_arrivals_json(arrivals: list, limit: int = 8) -> str:
    """Extract relevant fields, format them, and return a structured JSON string."""
    if not arrivals:
        return json.dumps({"station_id": STATION_ID, "arrivals": []}, indent=2)

    # Sort arrivals by remaining time
    sorted_arrivals = sorted(arrivals, key=lambda x: x.get("timeToStation", 0))

    cleaned_data = {
        "station_id": STATION_ID,
        "query_timestamp": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "total_incoming_trains": len(arrivals),
        "arrivals": [],
    }

    for train in sorted_arrivals[:limit]:
        time_to_station_sec = train.get("timeToStation", 0)

        # Parse UTC timestamp into readable ISO format
        expected_arrival_raw = train.get("expectedArrival")
        expected_arrival_formatted = None
        if expected_arrival_raw:
            expected_dt = datetime.datetime.fromisoformat(
                expected_arrival_raw.replace("Z", "+00:00")
            )
            expected_arrival_formatted = expected_dt.strftime("%H:%M:%S")

        train_entry = {
            "vehicle_id": train.get("vehicleId", "N/A"),
            "line": train.get("lineName", "Unknown"),
            "destination": train.get("destinationName", "Unknown"),
            "platform": train.get("platformName", "TBD"),
            "current_location": train.get(
                "currentLocation", "Location unavailable"
            ),
            "time_to_station_seconds": time_to_station_sec,
            "minutes_away": round(time_to_station_sec / 60, 1),
            "expected_arrival_time": expected_arrival_formatted,
        }

        cleaned_data["arrivals"].append(train_entry)

    # Convert Python dict to JSON formatted string
    return json.dumps(cleaned_data, indent=2)


def save_json_to_file(json_data: str, filename: str = "tfl_arrivals.json"):
    """Write the JSON string to a file."""
    with open(filename, "w", encoding="utf-8") as file:
        file.write(json_data)
    print(f"Data successfully saved to '{filename}'.")


if __name__ == "__main__":
    raw_data = fetch_live_arrivals(STATION_ID)
    json_output = build_arrivals_json(raw_data)

    # Option 1: Print directly to stdout/terminal
    print(json_output)

    # Option 2: Save directly to a local JSON file
    save_json_to_file(json_output)
