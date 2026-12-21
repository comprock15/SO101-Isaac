"""LeRobot v3 export and read-back validation in the policy environment."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from .config import JOINTS, EVAL_SEEDS, COLOR_EVAL_SEEDS, fingerprint


def _export_sources(run):
    runs = [run] if isinstance(run, (str, Path)) else list(run)
    if not runs:
        raise ValueError("Specify at least one collection run.")
    sources, episodes, seen_runs, seen_seeds = [], [], set(), set()
    contract = None
    for source_index, item in enumerate(runs):
        directory = Path(item).resolve()
        if directory in seen_runs:
            raise ValueError(f"Duplicate source run: {directory}")
        seen_runs.add(directory)
        metadata = json.loads((directory / "run.json").read_text())
        if metadata["mode"] != "collect":
            raise ValueError("Training export accepts collection runs only, never evaluation runs.")
        cfg = metadata["config"]
        current_contract = {
            "fps": cfg["control_hz"],
            "cameras": cfg["cameras"],
            "adapter": cfg["adapter"],
        }
        if contract is None:
            contract = current_contract
        elif current_contract != contract:
            raise ValueError(f"Incompatible cameras, frame rate or joint calibration: {directory}")
        sources.append({"path": str(directory), "metadata": metadata})
        for path in sorted((directory / "successes").glob("seed-*/result.json")):
            result = json.loads(path.read_text())
            seed = result["seed"]
            if (seed < 10000 or seed in EVAL_SEEDS or seed in COLOR_EVAL_SEEDS
                    or not result["success"] or result.get("error")):
                raise ValueError(f"Invalid training episode: {path}")
            if seed in seen_seeds:
                raise ValueError(f"Duplicate seed across source runs: {seed}")
            seen_seeds.add(seed)
            if result.get("fps", cfg["control_hz"]) != cfg["control_hz"]:
                raise ValueError(f"Episode frame rate differs from its run: {path}")
            episodes.append((source_index, path.parent, result))
    if not episodes:
        raise ValueError("No successful demonstrations to export; diagnostics remain in failures/.")
    return sources, episodes


def export(run, destination, repo_id="local/so101-pick-place"):
    """Export successful completed archives from one or several collection runs."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new dataset directory: {destination}")
    sources, episodes = _export_sources(run)
    cfg = sources[0]["metadata"]["config"]
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    names = [f"{name}.pos" for name in JOINTS]
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
        "action": {"dtype": "float32", "shape": (6,), "names": names},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    }
    for camera, source_camera in (("front", "front"), ("left_wrist", "wrist")):
        width, height = cfg["cameras"][source_camera].get(
            "resolution", cfg["cameras"]["resolution"]
        )
        features[f"observation.images.{camera}"] = {
            "dtype": "image",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
    # Use the checkpoint's calibration for trainable columns; SI archive remains alongside the run.
    scale = np.array(cfg["adapter"]["scale_per_radian"], dtype=np.float32)
    offset = np.array(cfg["adapter"]["offset"], dtype=np.float32)
    ds = LeRobotDataset.create(
        repo_id,
        fps=cfg["control_hz"],
        root=destination,
        robot_type="so101_follower",
        features=features,
        use_videos=False,
        image_writer_threads=2,
    )
    source_map = []
    try:
        for source_index, episode, result in episodes:
            with np.load(episode / "trajectory.npz", allow_pickle=False) as data:
                count = len(data["state"])
                if (not count or data["state"].shape != (count, 6)
                        or data["action"].shape != (count, 6)
                        or data["done"].shape != (count,)
                        or data["timestamp"].shape != (count,)
                        or not np.isfinite(data["state"]).all()
                        or not np.isfinite(data["action"]).all()
                        or not data["done"][-1] or data["done"][:-1].any()
                        or result.get("frames", count) != count):
                    raise ValueError(f"Incomplete successful episode: {episode}")
                for i in range(count):
                    if (not np.isfinite(data["timestamp"][i])
                            or abs(float(data["timestamp"][i]) - i / cfg["control_hz"]) > 1e-8):
                        raise ValueError(
                            f"Invalid source timestamp in {episode}, frame {i}"
                        )
                    # LeRobot 0.4.4 generates timestamp=i/fps; explicit timestamps
                    # are rejected by its frame validator despite add_frame's API.
                    frame = {
                        "observation.state": data["state"][i] * scale + offset,
                        "action": data["action"][i] * scale + offset,
                        "next.done": np.array([data["done"][i]], dtype=bool),
                        "task": result["task"],
                    }
                    for source, target in (("front", "front"), ("wrist", "left_wrist")):
                        with Image.open(episode / source / f"{i:06d}.png") as image:
                            frame[f"observation.images.{target}"] = np.array(
                                image.convert("RGB")
                            )
                    ds.add_frame(frame)
                ds.save_episode()
                source_map.append(
                    {
                        "episode_index": len(source_map),
                        "seed": result["seed"],
                        "frames": count,
                        "source_run_index": source_index,
                        "source_run": sources[source_index]["path"],
                        "source_episode": str(episode),
                        "config_sha256": fingerprint(sources[source_index]["metadata"]["config"]),
                        "initial_position": result.get("initial_position"),
                        "target_center_xy": result.get(
                            "target_center_xy", sources[source_index]["metadata"]["config"]["target"]["center_xy"]
                        ),
                        "layout_variant": result.get("layout_variant", "default"),
                    }
                )
                print(f"Exported {len(source_map)}/{len(episodes)}: {episode.parent.parent.name}/{episode.name}", flush=True)
    finally:
        ds.stop_image_writer()
        ds.finalize()
    (destination / "course_provenance.json").write_text(
        json.dumps(
            {
                **({"source_run": sources[0]["metadata"]} if len(sources) == 1 else {}),
                "source_runs": sources,
                "episodes": source_map,
                "calibration": cfg["adapter"],
                "units": "checkpoint calibrated joint units",
            },
            indent=2,
        )
        + "\n"
    )
    return check(destination, repo_id)


def check(root, repo_id="local/so101-pick-place"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=Path(root), download_videos=False)
    source = json.loads((Path(root) / "course_provenance.json").read_text())
    expected_frames = sum(e["frames"] for e in source["episodes"])
    if ds.num_frames != expected_frames or ds.num_episodes != len(source["episodes"]):
        raise AssertionError(
            "LeRobot frame/episode counts do not match the source archive."
        )
    offset = 0
    for ep in source["episodes"]:
        for i in range(ep["frames"]):
            frame = ds[offset + i]
            assert int(frame["episode_index"]) == ep["episode_index"]
            assert int(frame["frame_index"]) == i
            assert abs(float(frame["timestamp"]) - i / ds.fps) < 1e-4
            assert bool(frame["next.done"]) == (i == ep["frames"] - 1)
            assert frame["task"]
            for key in ("observation.state", "action"):
                assert frame[key].shape == (6,) and frame[key].isfinite().all()
            for camera in ("front", "left_wrist"):
                rgb = frame[f"observation.images.{camera}"]
                assert rgb.ndim == 3 and rgb.shape[0] == 3 and rgb.isfinite().all()
                assert rgb.min() >= 0 and rgb.max() <= 1
        offset += ep["frames"]
    result = {
        "passed": True,
        "episodes": ds.num_episodes,
        "frames": ds.num_frames,
        "fps": ds.fps,
    }
    (Path(root) / "readback.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def videos(run):
    import av

    for result_path in sorted(Path(run).glob("*/seed-*/result.json")):
        result = json.loads(result_path.read_text())
        if not result["frames"]:
            continue
        folder = result_path.parent
        with av.open(str(folder / "diagnostic.mp4"), "w") as output:
            stream = output.add_stream("libx264", rate=result["fps"])
            sizes = []
            for name in ("front", "wrist"):
                with Image.open(folder / name / "000000.png") as image:
                    sizes.append(image.size)
            stream.width = sum(width for width, _ in sizes)
            stream.height = max(height for _, height in sizes)
            stream.pix_fmt = "yuv420p"
            for i in range(result["frames"]):
                images = []
                for name in ("front", "wrist"):
                    with Image.open(folder / name / f"{i:06d}.png") as im:
                        images.append(np.array(im.convert("RGB")))
                canvas = np.zeros((stream.height, stream.width, 3), dtype=np.uint8)
                x = 0
                for image in images:
                    height, width = image.shape[:2]
                    y = (stream.height - height) // 2
                    canvas[y : y + height, x : x + width] = image
                    x += width
                frame = av.VideoFrame.from_ndarray(canvas, format="rgb24")
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
