"""Parallel fetch of a folder of the public BatVision share (WebDAV), skipping camera/ images."""
import re, sys, os, subprocess
from concurrent.futures import ThreadPoolExecutor
BASE = "https://cloud.minesparis.psl.eu"
AUTH = ["-u", "qurl3oySgTmT85M:", "-H", "X-Requested-With: XMLHttpRequest"]
def propfind(path):
    out = subprocess.run(["curl", "-s", *AUTH, "-X", "PROPFIND", "-H", "Depth: 1", BASE + path], capture_output=True, text=True).stdout
    res = []
    for r in re.findall(r"<d:response>(.*?)</d:response>", out, re.S):
        h = re.search(r"<d:href>(.*?)</d:href>", r).group(1)
        if h == path: continue
        res.append((h, "<d:collection/>" in r))
    return res
def walk(path, skip):
    files = []
    for h, isdir in propfind(path):
        name = h.rstrip("/").split("/")[-1]
        if isdir:
            if name in skip: continue
            files += walk(h, skip)
        else:
            files.append(h)
    return files
def get(h, dest_root):
    rel = h.replace("/public.php/webdav/", "")
    dst = os.path.join(dest_root, rel.replace("%20", " "))
    if os.path.exists(dst) and os.path.getsize(dst) > 0: return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for _ in range(5):
        r = subprocess.run(["curl", "-s", "-f", *AUTH, BASE + h, "-o", dst + ".part"])
        if r.returncode == 0:
            os.rename(dst + ".part", dst); return 0
    print("FAILED", h, flush=True); return 1
if __name__ == "__main__":
    folder, dest = sys.argv[1], sys.argv[2]
    files = walk("/public.php/webdav/" + folder.strip("/") + "/", {"camera"})
    print(len(files), "files", flush=True)
    with ThreadPoolExecutor(8) as ex:
        fails = sum(ex.map(lambda h: get(h, dest), files))
    print("DONE failures", fails, flush=True)
