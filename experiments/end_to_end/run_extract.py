import argparse
import extract_features as ef

ef.main(argparse.Namespace(
    root=r"D:\GPU_Projects\ramz\data\data_B\ramz_export_v1_6b20306",
    out="feats",
    name="autoavsr_3291h",
    repo=r"D:\GPU_Projects\ramz\auto_avsr",
    ckpt=r"D:\GPU_Projects\ramz\checkpoints\vsr_trlrs2lrs3vox2avsp_base.pth",
    layer="encoder",
))