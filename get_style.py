import urllib.request

url = "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/1280px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg"

# We add a 'User-Agent' so the website thinks we are a browser
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/91.0.4472.124 Safari/537.36'}

print("Attempting to download style image...")

try:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as response, open("style.jpg", 'wb') as out_file:
        data = response.read()
        out_file.write(data)
    print("Success! Saved as style.jpg")
except Exception as e:
    print(f"Still blocked: {e}")