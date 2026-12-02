# Copyright 2025 lda community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Jinhui YE / HKUST University] in [2025].

import argparse
import logging
import os
import socket
import sys
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[4]
ROBOCASA_ROOT = THIS_FILE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ROBOCASA_ROOT) not in sys.path:
    sys.path.insert(0, str(ROBOCASA_ROOT))

from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
from lawa_policy.deploy_policy import LAWAServerPolicyAdapter, get_model


def main(args) -> None:
    WebsocketPolicyServer.validate_access(
        args.host, os.environ.get("LAWA_POLICY_API_KEY"), args.max_message_bytes
    )
    usr_args = {
        "ckpt_setting": args.ckpt_path,
        "device": args.device,
        "mixed_precision": args.mixed_precision,
        "dataset_stats_path": args.dataset_stats_path,
        "sim_cfg_name": args.sim_cfg_name,
        "sim_cfg_path": args.sim_cfg_path,
        "sim_task": args.sim_task,
        "action_horizon": args.action_horizon,
        "replan_steps": args.replan_steps,
        "num_inference_steps": args.num_inference_steps,
        "sigma_shift": args.sigma_shift,
        "seed": args.seed,
        "text_cfg_scale": args.text_cfg_scale,
        "negative_prompt": args.negative_prompt,
        "rand_device": args.rand_device,
        "tiled": args.tiled,
        "latent_action_perturbation": args.latent_action_perturbation,
        "latent_action_noise_std": args.latent_action_noise_std,
        "timing_enabled": args.timing_enabled,
        "save_forward_outputs": args.save_forward_outputs,
        "save_attention_maps": args.save_attention_maps,
        "attention_last_n_layers": args.attention_last_n_layers,
        "attention_alpha": args.attention_alpha,
        "attention_colormap": args.attention_colormap,
        "attention_save_every": args.attention_save_every,
        "attention_max_maps_per_episode": args.attention_max_maps_per_episode,
        "save_root": args.save_root,
        "task_name": args.task_name,
    }
    policy = get_model(usr_args)
    server_policy = LAWAServerPolicyAdapter(policy)

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    # start websocket server
    server = WebsocketPolicyServer(
        policy=server_policy,
        host=args.host,
        api_key=os.environ.get("LAWA_POLICY_API_KEY"),
        max_message_bytes=args.max_message_bytes,
        port=args.port,
        idle_timeout=args.idle_timeout,
        metadata={"env": "robocasa", "policy_name": "lawa"},
    )
    logging.info("server running ...")
    server.serve_forever()


def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--wan_path", type=str, default=None)
    parser.add_argument("--vlm_path", type=str, default=None)
    parser.add_argument(
        "--config_path",
        type=str,
        default=str(ROBOCASA_ROOT / "lawa_policy" / "deploy_policy.yml"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--mixed_precision", type=str, default="bf16")
    parser.add_argument("--dataset_stats_path", type=str, required=True)
    parser.add_argument("--sim_cfg_name", type=str, default="sim_robocasa.yaml")
    parser.add_argument("--sim_cfg_path", type=str, default=None)
    parser.add_argument("--sim_task", type=str, default=None)
    parser.add_argument("--action_horizon", type=int, default=None)
    parser.add_argument("--replan_steps", type=int, default=8)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--sigma_shift", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--text_cfg_scale", type=float, default=1.0)
    parser.add_argument("--negative_prompt", type=str, default="")
    parser.add_argument("--rand_device", type=str, default="cpu")
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument(
        "--latent_action_perturbation",
        type=str,
        choices=("none", "gaussian", "zero", "shuffle"),
        default=None,
        help=(
            "Inference-only latent-action ablation. 'gaussian' adds a fixed "
            "N(0, std^2) tensor at every denoising step; 'zero' replaces the "
            "model-visible latent action with zeros; 'shuffle' permutes only "
            "the temporal T dimension of [B,C,T,H,W]."
        ),
    )
    parser.add_argument(
        "--latent_action_noise_std",
        type=float,
        default=None,
        help="Gaussian latent-action noise standard deviation.",
    )
    parser.add_argument("--timing_enabled", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--max_message_bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument(
        "--save_forward_outputs",
        action="store_true",
        help="Save per-forward action/grid/meta outputs.",
    )
    parser.add_argument(
        "--save_images",
        action="store_true",
        help="Enable legacy frame grid saving in deploy_policy.",
    )
    parser.add_argument(
        "--save_attention_maps",
        action="store_true",
        help=(
            "Save action-token attention to first-frame vision tokens as raw "
            "arrays, metadata, and observation heatmap overlays."
        ),
    )
    parser.add_argument(
        "--attention_last_n_layers",
        type=int,
        default=1,
        help="Average attention over the final N MoT layers (default: 1).",
    )
    parser.add_argument(
        "--attention_alpha",
        type=float,
        default=0.55,
        help="Heatmap opacity in [0,1] (default: 0.55).",
    )
    parser.add_argument(
        "--attention_colormap",
        type=str,
        default="turbo",
        help="Matplotlib colormap for the heatmap overlay (default: turbo).",
    )
    parser.add_argument(
        "--attention_save_every",
        type=int,
        default=1,
        help="Capture one map every N policy replans (default: 1).",
    )
    parser.add_argument(
        "--attention_max_maps_per_episode",
        type=int,
        default=1,
        help="Maximum maps per episode; 0 means unlimited (default: 1).",
    )
    parser.add_argument(
        "--save_root",
        type=str,
        default=None,
        help="Root directory for server output logs.",
    )
    parser.add_argument(
        "--task_name",
        type=str,
        default=None,
        help="Sub-directory name under save_root for this server instance.",
    )
    parser.add_argument(
        "--idle_timeout",
        type=int,
        default=1800,
        help="Idle timeout in seconds, -1 means never close",
    )
    return parser


def start_debugpy_once():
    """start debugpy once"""
    import debugpy
    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("127.0.0.1", 10095))
    print("Waiting for VSCode attach on 127.0.0.1:10095 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = build_argparser()
    args = parser.parse_args()
    if os.getenv("DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}:
        print("DEBUGPY is enabled")
        start_debugpy_once()
    main(args)
