import urllib.request
import urllib.error
import ssl

print("Testing raw network connection to api.openai.com...")

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

req = urllib.request.Request("https://api.openai.com/v1/models")
try:
    response = urllib.request.urlopen(req, timeout=10, context=ctx)
    print(f"Connection SUCCESS. HTTP Status: {response.status}")
except urllib.error.HTTPError as e:
    # HTTPError means we connected but got an error (e.g. 401 Unauthorized because no API key)
    # This still means network connection successful
    print(f"Connection SUCCESS (Network level). HTTP Status: {e.code}")
except urllib.error.URLError as e:
    print(f"Connection FAILED (Network level). Reason: {e.reason}")
except Exception as e:
    print(f"Unexpected error: {e}")
