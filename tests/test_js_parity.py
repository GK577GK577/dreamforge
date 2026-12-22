"""The browser engine must compute the same numbers as PyTorch."""
import json, shutil, subprocess
import numpy as np
import pytest
import torch
from dreamforge.export import pack
from dreamforge.model import ActorCritic, Config, WorldModel
from dreamforge.train import save

JS = r"""
const {Model}=require(process.argv[1]).DreamForge,fs=require('fs'),d=process.argv[2];
const b=fs.readFileSync(d+'/w.bin'),m=new Model(JSON.parse(fs.readFileSync(d+'/m.json')),b.buffer.slice(b.byteOffset,b.byteOffset+b.length));
const i=JSON.parse(fs.readFileSync(d+'/in.json')),s={h:Float32Array.from(i.h),z:Float32Array.from(i.z)},h=m.recur(s,i.a),f=m.feat({h,z:s.z}),A=x=>Array.from(x);
console.log(JSON.stringify({h:A(h),prior:A(m.prior(h)),post:A(m.posterior(h,i.rgb)),dec:A(m.decode(f)),pi:m.policy(f),value:m.value(f),reward:m.reward(f),cont:m.cont(f)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_js_matches_pytorch(tmp_path):
    torch.manual_seed(3)
    c = Config(deter=64, hidden=64, depth=8)
    wm, ac = WorldModel(c), ActorCritic(c)
    for m in (wm.reward[-1], ac.actor[-1], ac.critic[-1]):
        torch.nn.init.normal_(m.weight, std=0.05)
    for net in (wm, ac):  # compare at the precision that ships
        for p in net.parameters():
            p.data = p.data.half().float()
    save(tmp_path / "model.pt", wm, ac, c)
    man, blob = pack(tmp_path / "model.pt")
    (tmp_path / "m.json").write_text(json.dumps(man)), (tmp_path / "w.bin").write_bytes(blob)
    h, z = torch.randn(1, 64).tanh(), torch.eye(16)[torch.randint(0, 16, (1, 16))].flatten(1)
    rgb = torch.randint(0, 256, (1, 32, 32, 3), dtype=torch.uint8)
    (tmp_path / "in.json").write_text(json.dumps(dict(h=h[0].tolist(), z=z[0].tolist(), a=2, rgb=rgb.flatten().tolist())))
    out = json.loads(subprocess.run(["node", "-e", JS, "./web/dreamforge.js", str(tmp_path)], capture_output=True, text=True, check=True).stdout)
    with torch.no_grad():
        nh = wm.recur(h, z, torch.tensor([2]))
        f = torch.cat([nh, z], -1)
        want = dict(h=nh, prior=wm.logits(wm.prior(nh)).exp(), post=wm.logits(wm.post(torch.cat([nh, wm.embed(rgb)], -1))).exp(),
                    pi=ac.policy(f).probs, value=wm.twohot.mean(ac.critic(f)), reward=wm.twohot.mean(wm.reward(f)), cont=wm.cont(f).sigmoid())
        dec = wm.decode(f).clamp(0, 1).mul(255).flatten().numpy()
    for k, v in want.items():
        np.testing.assert_allclose(np.ravel(out[k]), v.flatten().numpy(), atol=2e-5, err_msg=k)
    np.testing.assert_allclose(out["dec"], dec, atol=0.51)
