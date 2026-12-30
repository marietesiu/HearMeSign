"""Copy the MediaPipe (pose + hands, no face) model and its I3D/MediaPipe rule into models/.

Takes runs/mp1 (train_kp.py with KP_LAYOUT=gpu) and runs/fuse_i3d2_mp1/fuse.json (fuse.py)
from ~/Claude/ASL's output folder. After this, asl_model.py combines I3D + MediaPipe.
To go back to the keypoint + I3D average: delete models/mp.pt and models/mp.json.
Usage: python install_mp_model.py [MP_RUN_DIR] [FUSE_DIR]
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.expanduser("~/data/ASL_work/runs")


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "mp1")
    fdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RUNS, "fuse_i3d2_mp1")
    with open(os.path.join(run, "config.json")) as fh:
        cfg = json.load(fh)
    with open(os.path.join(fdir, "fuse.json")) as fh:
        rule = json.load(fh)
    if cfg["layout"] != "gpu":
        raise SystemExit(f"{run} is not a MediaPipe (KP_LAYOUT=gpu) run")
    cfg.update({k: rule[k] for k in ("w_i3d", "w_mp", "ratio", "i3d_unsure_below", "mp_backup_below")})
    for split in ("test", "test_ms"):
        f = os.path.join(fdir, f"report_{split}.json")
        if os.path.exists(f):
            with open(f) as fh:
                cfg[f"fused_{split}_accuracy"] = json.load(fh)["overall"]
    models = os.path.join(HERE, "models")
    shutil.copyfile(os.path.join(run, "final.pt"), os.path.join(models, "mp.pt.tmp"))
    with open(os.path.join(models, "mp.json.tmp"), "w") as fh:
        json.dump(cfg, fh, indent=1)
    os.replace(os.path.join(models, "mp.pt.tmp"), os.path.join(models, "mp.pt"))
    os.replace(os.path.join(models, "mp.json.tmp"), os.path.join(models, "mp.json"))
    print(f"installed {run}/final.pt -> models/mp.pt; rule: {cfg['w_i3d']:.0%} I3D / "
          f"{cfg['w_mp']:.0%} MediaPipe, MediaPipe alone when I3D < {cfg['i3d_unsure_below']:.2f} "
          f"and MediaPipe >= {cfg['ratio']}x as sure; MediaPipe only runs when I3D is < "
          f"{cfg['mp_backup_below']:.2f} sure. Restart the server to use it.")


if __name__ == "__main__":
    main()
