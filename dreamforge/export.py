"""Pack weights (float16) for the browser and build one self-contained web/dist/index.html."""
import argparse, base64, json
from pathlib import Path
import numpy as np
from .train import load


def pack(path):
    wm, ac, c = load(path)
    items = list(wm.state_dict().items()) + [(k, v) for k, v in ac.state_dict().items() if k.startswith(("actor", "critic"))]
    tensors, blobs, off = [], [], 0
    for k, v in items:
        a = v.numpy().astype("<f2").ravel()
        assert np.isfinite(a).all(), k
        tensors.append([k, list(v.shape), off, a.size]), blobs.append(a)
        off += a.size
    cfg = dict(grid=c.grid, channels=c.channels, groups=c.groups, classes=c.classes, unimix=c.unimix)
    return dict(config=cfg, tensors=tensors, params=off), np.concatenate(blobs).tobytes()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    man, blob = pack(Path(p.parse_args().run) / "model.pt")
    web, dist = Path("web"), Path("web/dist")
    dist.mkdir(exist_ok=True)
    html = (web / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*ENGINE*/", (web / "dreamforge.js").read_text(encoding="utf-8"))
    html = html.replace("/*MANIFEST*/null", json.dumps(man)).replace("/*WEIGHTS*/", base64.b64encode(blob).decode())
    (dist / "index.html").write_text(html, encoding="utf-8")
    print(f"{man['params']:,} parameters, {len(html) / 1e6:.1f} MB")
