"""A run interrupted and resumed must end with exactly the weights of an uninterrupted run."""
import sys
import torch
from dreamforge import train


def run(monkeypatch, tmp_path, name, frames):
    monkeypatch.chdir(tmp_path)
    monkeypatch.chdir(tmp_path)
    argv = f"train --name {name} --frames {frames} --prefill 160 --batch 4 --length 8 --eval-every 200".split()
    monkeypatch.setattr(sys, "argv", argv)
    real = train.Replay  # size the buffer for the longer run so both share one replay
    monkeypatch.setattr(train, "Replay", lambda steps, n, seed: real(100, n, seed=seed))
    monkeypatch.setattr(train, "evaluate", lambda act, n, seed: (torch.zeros(1), torch.zeros(1)))
    train.main()
    monkeypatch.undo()
    return torch.load(f"runs/{name}/model.pt", weights_only=True)


def test_resume_is_exact(tmp_path, monkeypatch):
    whole = run(monkeypatch, tmp_path, "whole", 400)
    run(monkeypatch, tmp_path, "cut", 200)
    cut = run(monkeypatch, tmp_path, "cut", 400)
    for part in ("wm", "ac"):
        assert all(torch.equal(whole[part][k], cut[part][k]) for k in whole[part])
