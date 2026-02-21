import requests

def fetch_url(url):
    """
    Sends a GET request to the specified URL and returns the response content.

    Args:
        url (str): The URL to request.

    Returns:
        str: The response content as text.

    Raises:
        requests.RequestException: If the request fails.
    """
    response = requests.get(url)
    response.raise_for_status()
    return response.text