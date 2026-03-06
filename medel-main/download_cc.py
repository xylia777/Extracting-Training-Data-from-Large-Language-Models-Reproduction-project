import urllib.request, gzip, os

os.makedirs("CC2021-05", exist_ok=True)
CRAWL_ID = "CC-MAIN-2021-21"
BASE = "https://data.commoncrawl.org"

# 下载 wet.paths.gz
urllib.request.urlretrieve(f"{BASE}/crawl-data/{CRAWL_ID}/wet.paths.gz", "CC2021-05/wet.paths.gz")

# 读取前1个路径
with gzip.open("CC2021-05/wet.paths.gz", "rt") as f:
    path = next(f).strip()

url = f"{BASE}/{path}"
dst = "CC2021-05/" + os.path.basename(path)
print("Downloading", url)
urllib.request.urlretrieve(url, dst)
print("Saved to", dst)
