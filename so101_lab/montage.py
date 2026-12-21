"""Combine recorded episodes into an annotated, accelerated MP4."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _episodes(runs):
    episodes, seen = [], set()
    for run in runs:
        run = Path(run).resolve()
        if run in seen:
            raise ValueError(f"Duplicate run: {run}")
        seen.add(run)
        metadata = json.loads((run / "run.json").read_text())
        order = {int(seed): i for i, seed in enumerate(metadata.get("seeds", []))}
        current, seeds = [], set()
        for directory in ("successes", "failures"):
            for path in (run / directory).glob("seed-*/result.json"):
                result = json.loads(path.read_text())
                seed = int(result["seed"])
                if seed in seeds:
                    raise ValueError(f"Duplicate episode seed {seed} in {run}")
                seeds.add(seed)
                count = int(result["frames"])
                rate = float(result.get("fps", metadata["config"]["control_hz"]))
                if count < 0 or not math.isfinite(rate) or rate <= 0:
                    raise ValueError(f"Invalid frame count or frame rate: {path}")
                current.append({
                    "folder": path.parent, "run": str(run), "seed": seed,
                    "frames": count, "source_fps": rate,
                    "success": bool(result["success"]) and not result.get("error"),
                    "error": result.get("error"),
                })
        current.sort(key=lambda ep: (order.get(ep["seed"], len(order)), ep["seed"]))
        episodes.extend(current)
    if not episodes:
        raise ValueError("No completed episodes with result.json in successes/ or failures/.")
    return episodes


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _label(draw, text, font, width, height, *, right=False, bottom=False, color="white"):
    bbox = draw.textbbox((0, 0), text, font=font)
    padding, margin = 10, 16
    box_width = bbox[2] - bbox[0] + 2 * padding
    box_height = bbox[3] - bbox[1] + 2 * padding
    x = width - margin - box_width if right else margin
    y = height - margin - box_height if bottom else margin
    draw.rounded_rectangle((x, y, x + box_width, y + box_height), radius=8,
                           fill=(0, 0, 0, 190))
    draw.text((x + padding - bbox[0], y + padding - bbox[1]), text,
              font=font, fill=color)


def montage(runs, destination, *, speed=10.0, fps=30, height=720):
    """Use recorded PNGs, preserving camera aspect ratios and episode ordering.

    Frames are sampled on the accelerated timeline at a fixed output FPS.
    Episodes without recorded images receive a half-second placeholder card.
    """
    import av

    if not math.isfinite(speed) or speed <= 0 or fps <= 0 or height < 240:
        raise ValueError("Use positive speed/FPS and output height >= 240.")
    destination = Path(destination).resolve()
    if destination.suffix.lower() != ".mp4":
        raise ValueError("Output must be an .mp4 file.")
    manifest_path = destination.with_suffix(".json")
    if destination.exists() or manifest_path.exists():
        raise FileExistsError(f"Choose a new video filename: {destination}")
    episodes = _episodes(runs)
    sizes = {"front": (0, 0), "wrist": (0, 0)}
    for episode in episodes:
        if not episode["frames"]:
            continue
        for camera in sizes:
            with Image.open(episode["folder"] / camera / "000000.png") as image:
                width, h = image.size
                sizes[camera] = (max(width, sizes[camera][0]), max(h, sizes[camera][1]))
    if not any(w for w, _ in sizes.values()):
        sizes = {"front": (1280, 720), "wrist": (640, 480)}
    native_width = sum(w for w, _ in sizes.values())
    native_height = max(h for _, h in sizes.values())
    scale = height / native_height
    output_height = height + height % 2
    output_width = max(2, 2 * round(native_width * scale / 2))
    front_width = round(sizes["front"][0] * scale)
    font = _font(max(18, round(output_height * 0.045)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{destination.stem}-", suffix=".mp4",
                            dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    records, frame_cursor = [], 0
    try:
        with av.open(str(temporary_path), "w", format="mp4") as output:
            stream = output.add_stream("libx264", rate=fps)
            stream.width, stream.height = output_width, output_height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "20", "preset": "medium"}
            for number, episode in enumerate(episodes, 1):
                count = episode["frames"]
                output_frames = (
                    max(1, math.ceil(count * fps / (episode["source_fps"] * speed)))
                    if count else max(1, round(0.5 * fps))
                )
                for index in range(output_frames):
                    canvas = Image.new("RGB", (output_width, output_height), "black")
                    if count:
                        source_index = min(count - 1, math.floor(
                            index * speed * episode["source_fps"] / fps
                        ))
                        for camera, left, slot_width in (
                            ("front", 0, front_width),
                            ("wrist", front_width, output_width - front_width),
                        ):
                            path = episode["folder"] / camera / f"{source_index:06d}.png"
                            with Image.open(path) as source:
                                image = source.convert("RGB")
                                image.thumbnail((slot_width, output_height), Image.Resampling.LANCZOS)
                                canvas.paste(image, (
                                    left + (slot_width - image.width) // 2,
                                    (output_height - image.height) // 2,
                                ))
                    draw = ImageDraw.Draw(canvas, "RGBA")
                    _label(draw, f"episode #{number}", font, output_width, output_height)
                    _label(draw, "success" if episode["success"] else "fail", font,
                           output_width, output_height, right=True,
                           color="#4ade80" if episode["success"] else "#f87171")
                    _label(draw, f"seed #{episode['seed']}", font,
                           output_width, output_height, bottom=True)
                    if not count:
                        text = "No recorded frames"
                        bbox = draw.textbbox((0, 0), text, font=font)
                        draw.text(((output_width - bbox[2] + bbox[0]) // 2,
                                   output_height // 2), text, font=font, fill="white")
                    frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
                    for packet in stream.encode(frame):
                        output.mux(packet)
                records.append({
                    "episode_number": number, "source_run": episode["run"],
                    "seed": episode["seed"], "success": episode["success"],
                    "error": episode["error"], "source_frames": count,
                    "source_fps": episode["source_fps"],
                    "start_frame": frame_cursor, "output_frames": output_frames,
                    "start_s": frame_cursor / fps, "placeholder": not bool(count),
                })
                frame_cursor += output_frames
                print(f"Video episode {number}/{len(episodes)}: seed {episode['seed']}", flush=True)
            for packet in stream.encode():
                output.mux(packet)
        if destination.exists():
            raise FileExistsError(destination)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    manifest = {
        "video": str(destination), "speedup": speed, "fps": fps,
        "resolution": [output_width, output_height], "duration_s": frame_cursor / fps,
        "episodes": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "video": str(destination), "manifest": str(manifest_path),
        "episodes": len(records), "duration_s": frame_cursor / fps, "speedup": speed,
    }
