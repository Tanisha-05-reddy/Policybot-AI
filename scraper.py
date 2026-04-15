from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import time
import pandas as pd
import json

# ---------- SETUP ----------
options = Options()
options.add_argument("--start-maximized")

driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)

BASE_URL = "https://www.myscheme.gov.in/search/category/Education%20&%20Learning?page={}"

all_data = []
seen_links = set()

# ---------- SCROLL FUNCTION ----------
def scroll_page():
    last_height = driver.execute_script("return document.body.scrollHeight")

    while True:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        new_height = driver.execute_script("return document.body.scrollHeight")

        if new_height == last_height:
            break

        last_height = new_height


# ---------- MAIN ----------
for page in range(1, 15):   # ~150 schemes
    print(f"\n🌐 Page {page}")
    driver.get(BASE_URL.format(page))
    time.sleep(4)

    # 🔥 load all schemes
    scroll_page()

    links = driver.find_elements("xpath", "//a[contains(@href,'/schemes/')]")
    scheme_links = list(set([l.get_attribute("href") for l in links]))

    print(f"Found {len(scheme_links)} schemes")

    for link in scheme_links:

        if link in seen_links:
            continue

        seen_links.add(link)

        driver.get(link)
        time.sleep(4)

        try:
            title = driver.find_element("tag name", "h1").text
        except:
            title = "Unknown"

        try:
            content = driver.find_element("tag name", "body").text
        except:
            content = ""

        print("➡", title)

        all_data.append({
            "Scheme Name": title,
            "Full Details": content,
            "Link": link
        })

        # backup every 10
        if len(all_data) % 10 == 0:
            pd.DataFrame(all_data).to_csv("backup.csv", index=False)

# ---------- SAVE ----------
pd.DataFrame(all_data).to_csv("FINAL_DATA.csv", index=False)

with open("FINAL_DATA.json", "w") as f:
    json.dump(all_data, f, indent=4)

driver.quit()

print(f"\n✅ DONE — Collected {len(all_data)} schemes")