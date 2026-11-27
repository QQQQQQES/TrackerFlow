"""Import local simulation assets; optional official upstream weight download."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--workspace", type=Path,
                    help="Existing TrackFlow working directory with the original layout")
parser.add_argument("--phase2", type=Path, help="FlowPilot Phase 2 checkpoint")
parser.add_argument("--vae", type=Path, help="Wan2.2 VAE checkpoint")
parser.add_argument("--parent", type=Path, help="Student fine-tuning parent checkpoint")
parser.add_argument("--dataset", type=Path, help="Collected pilot17 dataset directory")
parser.add_argument("--unity-player", type=Path,
                    help="Tracker player directory (or its Tracker.x86_64 executable)")
parser.add_argument("--map", type=Path, help="environment.ply point cloud")
parser.add_argument("--download-weights", action="store_true")
args = parser.parse_args()

assets = root / "assets"
weights = assets / "weights"
weights.mkdir(parents=True, exist_ok=True)


def digest(path):
    """Hash a large asset without loading it into memory."""
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def install(source, target):
    source = Path(source).resolve()
    target = Path(target)
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() == source:
            return
        target.unlink()
    if target.exists():
        if digest(source) != digest(target):
            raise FileExistsError(f"Different asset already exists: {target}")
        return
    shutil.copy2(source, target)


def workspace_path(*parts):
    return args.workspace.resolve().joinpath(*parts) if args.workspace else None


phase2 = args.phase2 or workspace_path("third_party/FlowPilot/ckpt/phase2/ckpt_final.pt")
vae = args.vae or workspace_path("third_party/FlowPilot/ckpt/Wan2.2_VAE.pth")
parent = args.parent or workspace_path(
    "runs/marker_bulk_student_command_test/training/trained_delta.pt")
dataset = args.dataset or workspace_path("runs/braking_rule_ab_VunLRc")
map_file = args.map or workspace_path(
    "datasets/expansion_20261123/source_combined/environment.ply")
player = args.unity_player or workspace_path(
    "runs/fast_random60_no_abort_KL62p0/player")

if phase2:
    install(phase2, weights / "phase2.pt")
if vae:
    install(vae, weights / "Wan2.2_VAE.pth")
if args.download_weights:
    from huggingface_hub import hf_hub_download
    for repo, file, name in [
        ("YuDinging/FlowPilot", "ckpt/phase2/ckpt_final.pt", "phase2.pt"),
        ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", "Wan2.2_VAE.pth"),
    ]:
        install(Path(hf_hub_download(repo, file)), weights / name)

if dataset:
    source = Path(dataset).resolve()
    target = assets / "datasets/pilot17"
    if target.is_symlink():
        target.unlink()
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target,
                        ignore=shutil.ignore_patterns("*.mp4", "io", "__pycache__",
                                                      "*.log", "*.cs", "*.sh", "*.py"))
    elif not target.is_dir():
        raise FileExistsError(target)

if parent:
    install(parent, weights / "training_parent.pt")
    import torch
    parent_target = weights / "training_parent.pt"
    packet = torch.load(parent_target, map_location="cpu", weights_only=True)
    packet["source_checkpoint"] = "assets/weights/phase2.pt"
    torch.save(packet, parent_target)

if map_file:
    install(map_file, assets / "environment.ply")

if player:
    source = Path(player).resolve()
    if source.is_file():
        source = source.parent
    target = assets / "unity/player"
    if target.is_symlink():
        target.unlink()
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target, symlinks=False,
                        ignore=shutil.ignore_patterns("*.pdb", "*.log", "datasets",
                                                      "Tracker"))
    manifest = {}
    for path in sorted(target.rglob("*")):
        if path.is_file():
            manifest[str(path.relative_to(target))] = digest(path)
    (assets / "unity/manifest.json").write_text(json.dumps(manifest, indent=2))

print("Assets prepared in", assets)
