from pathlib import Path

DATA_CFG = dict(
    image_size=224,
    max_frames=8,
)


MODEL_CFG = dict(
    dim=768,
    image_size=DATA_CFG["image_size"],
    patch_size=14,
    channels=3,
    enc_depth=6,
    dec_depth=8,
    dim_head=64,
    heads=16,
    attn_dropout=0.0,
    ff_dropout=0.1,
    quant_dim=32,
    codebook_size=8,
    code_seq_len=16,
    encode_deltas=False,
    discarding_threshold=0.015,
    max_codebook_update_step=120_000,
    spatial_enc_type="dino_reg_base",
    use_lpips_loss=True,
    lpips_loss_weight=0.5,
    use_flow_loss=True,
    flow_loss_weight=0.1,
    flow_loss_kickin_step=60_000,
    flow_loss_warmup_steps=10_000,
)


