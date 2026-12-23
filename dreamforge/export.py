"""Pack weights (float16) for the browser and build one self-contained web/dist/index.html."""
import argparse, base64, json
from pathlib import Path
import numpy as np
from .joint_prior import load_joint
from .train import load


def pack(path):
    path = Path(path)
    wm, ac, c = load(path)
    items = list(wm.state_dict().items()) + [(k, v) for k, v in ac.state_dict().items() if k.startswith(("actor", "critic"))]
    if (path.parent / "joint.pt").exists():
        items += [("joint." + k, v) for k, v in load_joint(path.parent, c).state_dict().items()]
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
    p.add_argument("run", help="e.g. runs/dream-s2 (the README uses the median-scoring seed)")
    man, blob = pack(Path(p.parse_args().run) / "model.pt")
    web, dist = Path("web"), Path("web/dist")
    dist.mkdir(exist_ok=True)
    html = (web / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*ENGINE*/", (web / "dreamforge.js").read_text(encoding="utf-8"))
    html = html.replace("/*MANIFEST*/null", json.dumps(man)).replace("/*WEIGHTS*/", base64.b64encode(blob).decode())
    res = {k: json.loads(Path(f"results/{k}.json").read_text()) for k in ("scores", "dreams")}
    html = html.replace("/*RESULTS*/null", json.dumps(res))
    (dist / "index.html").write_text(html, encoding="utf-8")
    print(f"{man['params']:,} parameters, {len(html) / 1e6:.1f} MB")
