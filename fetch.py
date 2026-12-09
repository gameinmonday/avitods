import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import urllib.parse
import urllib.request
import time

root = Path(__file__).parent / "data"
public_key = "https://disk.yandex.ru/d/j5Z5loitHyjUjg"
base = "https://cloud-api.yandex.net/v1/disk/public/resources"
def api(params):
    url = base + "?" + urllib.parse.urlencode(dict(public_key=public_key, **params))
    with urllib.request.urlopen(url,timeout=60) as response:
        return json.load(response)
def download(entry):
    path = root / Path(entry["name"]).name
    if path.exists() and path.stat().st_size == entry["size"]:
        return
    for attempt in range(4):
        try:
            fresh = api({"path":entry["path"]})
            request=urllib.request.Request(fresh["file"])
            partial=path.with_suffix(path.suffix+".part")
            with urllib.request.urlopen(request,timeout=100) as response,partial.open("wb") as file:
                shutil.copyfileobj(response,file,1024*1024)
            assert partial.stat().st_size == entry["size"]
            with partial.open("rb") as file:
                assert hashlib.file_digest(file,"md5").hexdigest() == entry["md5"]
            partial.rename(path)
            print(path.name,path.stat().st_size,flush=True)
            return
        except Exception as exc:
            print(path.name,type(exc).__name__,str(exc)[:65],flush=True)
            time.sleep(2**attempt)
    raise RuntimeError(path.name)
root.mkdir(exist_ok=True)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    list(pool.map(download,api({"limit":100})["_embedded"]["items"]))
