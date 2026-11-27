"""Run one archived measured-state sample; save body and world control points."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from trackflow.runtime_paths import DEFAULT_CHECKPOINT,ROOT
from trackflow.snapshot_data import load_snapshot
from trackflow.trained_following_policy import TrainedFollowingPolicy

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sample",type=Path,default=ROOT/"examples/pilot/window_009")
parser.add_argument("--checkpoint",type=Path,default=DEFAULT_CHECKPOINT)
parser.add_argument("--output",type=Path,default=ROOT/"outputs/inference")
parser.add_argument("--steps",type=int,choices=[2,3,6],default=6)
parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
args=parser.parse_args()
item=load_snapshot(args.sample)
policy=TrainedFollowingPolicy(args.checkpoint,device=args.device)
controls=policy.predict(item["depth_video"][0],item["raw"],item["history"],
                        reference_error_body=np.zeros(9),denoising_steps=args.steps)[0]
args.output.mkdir(parents=True,exist_ok=False)
np.savez_compressed(args.output/"trajectory.npz",body_controls=controls,
                    world_controls=controls@item["rotation"].T+item["origin"],
                    measured_origin=item["origin"],rotation=item["rotation"])
(args.output/"report.json").write_text(json.dumps(dict(checkpoint=str(args.checkpoint),
    denoising_steps=args.steps,target_source="current/past simulator truth",
    history_span_s=.4,output_duration_s=1.6),indent=2))
print(args.output)
