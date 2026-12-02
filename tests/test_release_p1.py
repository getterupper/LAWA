"""CPU regression tests; no model downloads, CUDA, or simulator assets required.

The large model classes require optional vision dependencies at import time.
Their original loader methods are extracted unchanged and bound to tiny real
PyTorch modules so checkpoint I/O and validation are exercised without downloads.
"""
import ast
import asyncio
import logging
from pathlib import Path
import sys
import subprocess
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidStatus

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from lawa.utils.pytorch_utils import set_global_seed
from experiments.robotcasa.deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
from experiments.robotcasa.deployment.model_server.tools import msgpack_numpy


def extract(relative, name, cls=None, **namespace):
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body if cls else tree.body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    env = {"torch": torch, "Path": Path, "logger": logging.getLogger("test"), **namespace}
    exec(compile(ast.fix_missing_locations(module), str(relative), "exec"), env)
    return env[name]


class TinyLAQ(nn.Module):
    load_weights = extract("laq/model/latent_action_quantization.py", "load_weights", "LAQ")

    def __init__(self):
        super().__init__()
        self.enc_st_transformer = nn.Linear(2, 2)
        self.vq = nn.Module()
        self.vq.codebooks = nn.Parameter(torch.randn(2, 2))
        self.vq.register_buffer("codebooks_used", torch.zeros(2, dtype=torch.long))


def test_laq_missing_corrupt_and_complete(tmp_path):
    model = TinyLAQ()
    with pytest.raises(FileNotFoundError):
        model.load_weights(tmp_path / "missing.pt")
    path = tmp_path / "weights.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(Exception):
        model.load_weights(path)
    for wrapper in (None, "model", "module", "state_dict"):
        state = TinyLAQ().state_dict()
        torch.save(state if wrapper is None else {wrapper: state}, path)
        model.load_weights(path)
        assert all(torch.equal(model.state_dict()[k], v) for k, v in state.items())


@pytest.mark.parametrize("bad", ["encoder", "codebook", "shape", "unknown", "empty"])
def test_laq_bad_checkpoint_rejected_before_mutation(tmp_path, bad):
    model = TinyLAQ()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    state = TinyLAQ().state_dict()
    if bad == "encoder": del state["enc_st_transformer.weight"]
    elif bad == "codebook": del state["vq.codebooks"]
    elif bad == "shape": state["vq.codebooks"] = torch.ones(3, 3)
    elif bad == "unknown": state["unknown.weight"] = torch.ones(1)
    else: state = {}
    path = tmp_path / "weights.pt"
    torch.save(state, path)
    with pytest.raises(ValueError): model.load_weights(path)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())


def test_laq_auxiliary_allowlist_and_strict_mode(tmp_path):
    model = TinyLAQ()
    state = TinyLAQ().state_dict()
    del state["vq.codebooks_used"]
    for prefix in ("hand_mask_decoder", "to_hand_mask", "lpips", "flow_model"):
        state[prefix + ".weight"] = torch.ones(1)
    path = tmp_path / "weights.pt"
    torch.save(state, path)
    model.load_weights(path)
    with pytest.raises(ValueError): model.load_weights(path, strict=True)


@pytest.mark.parametrize("filename,cls", [("lawa.py", "LAWA"), ("lawa_libero.py", "LAWALibero")])
def test_policy_checkpoint_coverage(tmp_path, filename, cls):
    loader = extract("src/lawa/models/wan22/" + filename, "load_checkpoint", cls)
    model = SimpleNamespace(device="cpu", mot=nn.Linear(2, 2), proprio_encoder=nn.Linear(2, 2))
    mot = nn.Linear(2, 2).state_dict()
    proprio = nn.Linear(2, 2).state_dict()
    path = tmp_path / "weights.pt"
    for payload in ({"dit": mot}, {"mot": mot}, {"mot": {}, "proprio_encoder": proprio},
                    {"mot": mot, "proprio_encoder": {"weight": torch.zeros(3, 3)}}):
        before = model.mot.weight.clone()
        torch.save(payload, path)
        with pytest.raises(ValueError): loader(model, path)
        assert torch.equal(model.mot.weight, before)
    torch.save({"mot": mot, "proprio_encoder": proprio}, path)
    loader(model, path)
    assert torch.equal(model.mot.weight, mot["weight"])
    model.proprio_encoder = None
    with pytest.raises(ValueError): loader(model, path)
    torch.save({"mot": mot}, path)
    loader(model, path)


@pytest.mark.parametrize("seed", [0, 42, 1024, 2**32-1])
def test_seed_reproducibility_and_rank_offset(seed, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    set_global_seed(seed, rank_offset=False)
    a = nn.Linear(3, 2).weight.clone()
    monkeypatch.setenv("RANK", "3")
    set_global_seed(seed, rank_offset=False)
    assert torch.equal(a, nn.Linear(3, 2).weight)
    set_global_seed(seed)
    b = torch.rand(4)
    set_global_seed(seed)
    assert torch.equal(b, torch.rand(4))


@pytest.mark.parametrize("seed", [-1, 2**32, 1.5, True])
def test_invalid_seed(seed):
    with pytest.raises(ValueError): set_global_seed(seed)


def test_runtime_seeds_before_model_and_dataset(tmp_path, monkeypatch):
    captures = []
    def instantiate(*args, **kwargs):
        captures.append(nn.Linear(3, 2).weight.detach().clone())
        return object()
    def build_datasets(cfg):
        captures.append(torch.rand(4))
        return object(), None
    run = extract("src/lawa/runtime.py", "run_training",
        setup_logging=lambda **kw: None,
        logging=logging, misc=SimpleNamespace(register_work_dir=lambda p: None),
        OmegaConf=SimpleNamespace(to_container=lambda *a, **kw: {}, save=lambda *a: None),
        set_global_seed=set_global_seed, _resolve_train_device=lambda: "cpu",
        _normalize_mixed_precision=lambda x: x, _mixed_precision_to_model_dtype=lambda x: torch.float32,
        instantiate=instantiate, build_datasets=build_datasets,
        Wan22Trainer=lambda **kw: SimpleNamespace(train=lambda: None))
    cfg = SimpleNamespace(output_dir=str(tmp_path), seed=0, mixed_precision="no", model={}, data={})
    for rank in (0, 3):
        monkeypatch.setenv("RANK", str(rank))
        torch.manual_seed(100 + rank)
        run(cfg)
    assert torch.equal(captures[0], captures[2])
    assert torch.equal(captures[1], captures[3])


def test_seed_in_fresh_processes():
    code = (
        "import hashlib, torch; from lawa.utils.pytorch_utils import set_global_seed; "
        "set_global_seed(0, rank_offset=False); "
        "print(hashlib.sha256(torch.nn.Linear(3, 2).weight.detach().numpy().tobytes()).hexdigest())"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    hashes = []
    for rank in ("0", "3"):
        hashes.append(subprocess.check_output([sys.executable, "-c", code], env={**env, "RANK": rank}, text=True).strip())
    assert hashes[0] == hashes[1]


class Policy:
    def reset(self, episode_index=None): return {"episode_index": episode_index, "step_index": 0}
    def predict_action(self, **kwargs):
        if kwargs.get("fail"): raise RuntimeError("PRIVATE_SERVER_PATH")
        return {"actions": np.zeros((2, 3), dtype=np.float32)}


def test_access_and_protocol_validation():
    for host in ("0.0.0.0", "::", "192.0.2.1"):
        with pytest.raises(ValueError): WebsocketPolicyServer(Policy(), host=host)
        WebsocketPolicyServer(Policy(), host=host, api_key="test-token")
    server = WebsocketPolicyServer(Policy())
    for msg in ([], None, 2, {1: 2}, {"type": []}, {"payload": []}, {"episode_index": -1}):
        assert not server._route_message(msg)["ok"]
    assert server._route_message({"type": "reset", "payload": {"episode_index": 0}})["ok"]
    assert "PRIVATE_SERVER_PATH" not in str(server._route_message({"fail": True}))


def test_websocket_auth_size_errors_and_success():
    async def scenario():
        policy_server = WebsocketPolicyServer(Policy(), api_key="test-token", max_message_bytes=1024)
        async with serve(policy_server._handler, "127.0.0.1", 0,
                         process_request=policy_server._authenticate, max_size=1024) as server:
            uri = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            for headers in (None, {"Authorization": "Api-Key wrong"},
                            [("Authorization", "Api-Key test-token"), ("Authorization", "duplicate")]):
                with pytest.raises(InvalidStatus) as error:
                    async with connect(uri, additional_headers=headers): pass
                assert error.value.response.status_code == 401
            headers = {"Authorization": "Api-Key test-token"}
            async with connect(uri, additional_headers=headers) as ws:
                await ws.recv()
                for request in ({"type": "ping"}, {"type": "reset", "episode_index": 0}, {"observation": {}}):
                    await ws.send(msgpack_numpy.packb(request))
                    assert msgpack_numpy.unpackb(await ws.recv())["ok"]
                await ws.send(msgpack_numpy.packb({"fail": True}))
                assert "PRIVATE_SERVER_PATH" not in str(msgpack_numpy.unpackb(await ws.recv()))
                await ws.send(b"x" * 2048)
                with pytest.raises(ConnectionClosed): await ws.recv()
            async with connect(uri, additional_headers=headers) as ws:
                await ws.recv()
                await ws.send(b"\xc1")
                assert not msgpack_numpy.unpackb(await ws.recv())["ok"]
    asyncio.run(scenario())


def test_debug_flags_and_binding(monkeypatch):
    for file in ("experiments/robotcasa/deployment/model_server/server_policy.py",
                 "experiments/robotcasa/Robocasa_tabletop/eval_files/simulation_env.py"):
        tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
        conditions = [n.test for n in ast.walk(tree) if isinstance(n, ast.If) and 'os.getenv' in ast.unparse(n.test)]
        assert len(conditions) == 1
        for value, expected in (("0", False), ("false", False), ("", False), ("1", True), ("true", True)):
            monkeypatch.setenv("DEBUG", value)
            assert eval(compile(ast.Expression(conditions[0]), file, "eval"), {"os": __import__("os")}) == expected
        debugger = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "debugpy.listen")
        assert ast.literal_eval(debugger.args[0])[0] == "127.0.0.1"
