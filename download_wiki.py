import requests
import os

titles = [
    "Elon Musk",
    "Jeff Bezos",
    "Aliko Dangote",
    "Femi Otedola"
]

os.makedirs("wiki_articles", exist_ok=True)

headers = {
    "User-Agent": "MyRAGProject/1.0 (https://example.com)"
}

for title in titles:
    params = {
        "action": "query",
        "prop": "extracts",
        "titles": title,
        "explaintext": 1,
        "format": "json"
    }

    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params=params,
        headers=headers,
        timeout=30
    )

    print(f"\nProcessing: {title}")
    print("Status:", response.status_code)
    print("Content-Type:", response.headers.get("Content-Type"))

    if response.status_code != 200:
        print(response.text[:500])
        continue

    try:
        data = response.json()
    except Exception:
        print("Response is not JSON:")
        print(response.text[:500])
        continue

    page = next(iter(data["query"]["pages"].values()))
    text = page.get("extract", "")

    filename = title.replace(" ", "_") + ".txt"

    with open(f"wiki_articles/{filename}", "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Saved {filename}")