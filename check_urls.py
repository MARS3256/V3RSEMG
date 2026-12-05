import time
import urllib.request

urls = [
    ("7scenes-chess", "https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/chess.zip"),
    ("7scenes-fire", "https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/fire.zip"),
    ("tnt-truck", "https://storage.googleapis.com/tanks-and-temples/truck.tar.gz"),
    ("tnt-barn", "https://storage.googleapis.com/tanks-and-temples/barn.tar.gz"),
    ("hf-vggt", "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"),
    ("hf-pi3x", "https://huggingface.co/yyfz233/Pi3X/resolve/main/model.safetensors"),
    ("hf-da3", "https://huggingface.co/depth-anything/DA3-LARGE-1.1/resolve/main/model.safetensors"),
]

for name, u in urls:
    t = time.time()
    try:
        req = urllib.request.Request(u, method="HEAD")
        r = urllib.request.urlopen(req, timeout=30)
        cl = r.headers.get("Content-Length")
        mb = round(int(cl) / 2 ** 20, 1) if cl else "?"
        print(f"{name:14s} {r.status} {mb} MB  {round(time.time()-t,2)}s")
    except Exception as e:
        print(f"{name:14s} ERR {type(e).__name__}: {e}  {round(time.time()-t,2)}s")