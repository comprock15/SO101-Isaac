# SO-101 pick-and-place laboratory

A self-contained course module for a contact-driven SO-101 arm in Isaac Sim 5.1.0,
with an IK expert, LeRobot demonstration export, and an isolated SmolVLA process.
All source assets and model files come from immutable public URLs. No developer
container, home directory, cache, ROS installation, physical robot, or Hugging Face
account is required.

**Measured with the original yellow robot on RTX 3060 GPU 0, driver 535.230.02:** the expert passed **20/20**
fixed seeds; SmolVLA scored **0/20** without execution errors. Simultaneous
simulator/inference memory peaked at **3,348 MiB** (sampled). Physical LeRobot
export/read-back and 32 software tests passed. Both installation paths and the quickstart from a clean local Git clone passed.
A published checkout on an empty Docker image store remains a release check. See
[VALIDATION.md](VALIDATION.md) for evidence and limits.

The current scene uses white printed robot parts and dark servos, matching the
course robots. `robot.printed_color` in `configs/default.json` controls the RGB
plastic color. This scene override preserves the pinned upstream asset and its
checksums. The results above predate the color change; the fixed 20-seed evaluation has not been repeated for the white
robot. The white scene passed camera/reset/joint-motion
checks: [top view](validation/white-scene-top.png),
[wrist view](validation/white-scene-wrist.png). Newly recorded videos show the
[expert](validation/expert-pilot.mp4) succeeding in 18.5 s and
[SmolVLA](validation/smolvla-example.mp4) timing out after 30 s on the same
demonstration seed (10000), both with the white robot. These single episodes are
separate from the historical benchmark.

## Requirements and licenses

Use Linux x86-64 (Ubuntu 22.04 or 24.04), Docker Engine, NVIDIA Container Toolkit,
an NVIDIA RTX GPU, at least 32 GB RAM, and approximately 90 GB free disk space for
images, downloads, build intermediates, and initial recordings. Larger datasets
need additional storage. Internet access is required for the initial build and
asset download. The base image is about 7.6 GB compressed / 15.1 GB unpacked; the complete course
image is approximately 38.7 GB. Allow tens of
minutes for a first build and several minutes for a first cold RTX startup.

The course validation target is **RTX 3060 12 GB, host GPU 0**. NVIDIA's published
Isaac Sim 5.1 reference requirements specify RTX 4080 / 16 GB and Linux driver
580.65.06. The image declares a 570.169 reference minimum. An older driver is
reported as a warning and must pass the actual scene checks; installation never
changes the host driver. The smaller course target needs an actual joint
simulator/inference memory test. The default cameras are front 1280×720 and wrist 640×480, with one environment. CPU physics
still requires an RTX GPU for the cameras. H100/A100 do not provide that renderer.
See [NVIDIA's requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html).

Before running, read the [Isaac Sim license](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/licenses.html)
and the [container terms](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim).
`ACCEPT_EULA=Y` expresses your acceptance; the wrapper requires you to set it.
`PRIVACY_CONSENT` defaults to `N`. SO-101 assets and the policy have separate
Apache-2.0 licenses; the VLM configuration/tokenizer is also Apache-2.0. See
[PROVENANCE.md](PROVENANCE.md). The Dockerfile does not embed model weights or CAD
files: the fetch command downloads them to your own data directory.

Install Docker following [Docker's Ubuntu instructions](https://docs.docker.com/engine/install/ubuntu/).
Install NVIDIA Container Toolkit following
[NVIDIA's installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
then configure its Docker runtime as described there. Check the host first:

```bash
nvidia-smi -i 0
# After installing the toolkit:
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

The last two commands change host configuration and restart Docker; coordinate
with other users of a shared machine. They are installation instructions, not
commands performed by the module.

## Fresh-clone quickstart (Docker)

Run these commands in a terminal on the GPU host. No notebook is needed.

```bash
git clone https://github.com/comprock15/SO101-Isaac.git
cd SO101-Isaac

docker build -t so101-course:0.1 .
export ACCEPT_EULA=Y
export GPU_INDEX=0
./scripts/run-local.sh doctor
./scripts/run-local.sh fetch
./scripts/run-local.sh convert
./scripts/run-local.sh check-kinematics
./scripts/run-local.sh check-scene --output runs/scene-check
```

Use a repository revision containing this module. Until the changes are published,
these commands describe the intended published checkout; a clone of an older
revision will not contain this directory.

The first build installs the simulator and policy runtimes into the course image.
`run-local.sh` then mounts this checkout at `/opt/so101`, so edits to Python code,
configs, scripts and notebooks are used immediately; they do not require an image
rebuild. Rebuild the image when you change the Dockerfile or Python dependency
locks. If you already have the working `so101-course:0.1` image from `run.sh`,
you can skip the build and use the same commands with `run-local.sh`.

`fetch` verifies SHA-256 and size for every file in [sources.lock.json](sources.lock.json).
The robot URDF and all referenced meshes are pinned to a Git commit. The model,
its normalization statistics, and the VLM configuration/tokenizer have separate
pinned Hugging Face revisions. A corrupted cache is re-downloaded. Use
`fetch --offline` to verify without network access. `convert` imports the URDF
with Isaac Sim's built-in importer, a fixed base and convex
collision decomposition. The conversion copy drops the geometry-free TCP marker
so its zero-inertia dummy link does not become a rigid body. It hashes the
resulting USD bundle. A changed source revision or conversion recipe invalidates this derived cache.

Inspect `runs/scene-check/front.png` and `wrist.png`. `check-scene` tests both RGB
cameras, an A–B–A seeded reset, front-camera coverage of the cube and target, and
joint tracking, changing frames after movement, and the actual physics/control
timing. Camera focal length and sensor aperture are
expressed in metres in the configuration. The renderer uses a common 100× scale
for both optical lengths, preserving the pinhole field of view while avoiding
clamping at very small focal lengths; depth of field is disabled. See the
[USD camera units](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html). Run a short static scene with:

```bash
./scripts/run-local.sh scene --seed 0 --seconds 5 --output runs/preview
```

The wrapper selects one physical GPU with Docker; **inside the container it is
GPU 0**. For another host GPU, change `GPU_INDEX`, leaving CLI `--gpu 0` and
`--policy-device cuda:0`. By default everything is headless. `--gui` is available
for a manually launched container with a working X11/Wayland display and the
required display mounts; the standard wrapper deliberately targets headless use.

## Run a first task

After the quickstart checks have passed, run a short scene preview and one expert
episode. These commands create new output folders under `runs/`; choose different
folder names if you already have results with these names.

```bash
export ACCEPT_EULA=Y
export GPU_INDEX=0

# Render the scene and save front/wrist camera frames.
./scripts/run-local.sh scene --seed 0 --seconds 5 --output runs/preview

# Run the built-in expert once, recording a diagnostic video.
./scripts/run-local.sh evaluate --policy expert --output runs/expert-one --video

# Check the recorded result and task-success metrics.
./scripts/run-local.sh audit --run runs/expert-one
```

The preview writes `front.png` and `wrist.png`. An evaluation writes a
`run.json`, per-episode traces and (with `--video`) diagnostic videos. The
evaluator uses the fixed evaluation seed list; inspect `run.json` for the
success count and rate. A run that reports execution errors or no valid success
rate is an infrastructure failure, not a 0% policy result.

## Record demonstrations

Expert demonstrations use seeds starting at 10000. `--episodes` is the total
number of episodes; collection saves successes and failures separately. Two
parallel expert environments are supported, but throughput depends on the host.

```bash
./scripts/run-local.sh collect \
  --policy expert --num-envs 2 --seed 10000 --episodes 100 \
  --output runs/demos-100 --video

# Export only completed successful episodes to a LeRobot dataset.
./scripts/run-local.sh export \
  --run runs/demos-100 --dataset runs/lerobot-demos-100

# Read all exported frames back with the LeRobot loader.
./scripts/run-local.sh check-dataset --dataset runs/lerobot-demos-100
```

Use a fresh destination for every collection and export. The export command
rejects an existing dataset directory. To combine several collection runs, pass
all their paths after `--run`; only completed successful episodes are included.
See [Export successful episodes from several runs](#export-successful-episodes-from-several-runs)
for the multi-run example.

## Local code and GPU selection

`run-local.sh` uses the course image's tested simulator and policy environments,
and bind mounts the current checkout over the source baked into that image. This
avoids the local wheel runtime that triggered an `ld.so` assertion during Kit
startup on this host. The image itself is built once; source changes are visible
on the next invocation without rebuilding.

If the NVIDIA Container Toolkit hook fails with an NVML error before Python
starts, but `nvidia-smi -i 0` and the selected GPU still work, both launchers support
an explicit fallback:

```bash
export SO101_GPU_MODE=direct
./scripts/run-local.sh check-scene --output runs/direct-scene-check
```

This exposes only the selected GPU device nodes and mounts the **already installed**
host CUDA/Vulkan driver libraries read-only into a container using `runc`.
It does not install a driver, disable Isaac's driver checks, change the Docker
daemon, or require `--privileged`. It currently targets Linux x86-64 systems with
NVIDIA libraries in `/usr/lib/x86_64-linux-gnu`. A working CUDA tensor alone does
not certify rendering; require `check-scene` and the task acceptance checks.
The small Kit application and synchronous Replicator capture are shared by both
installation paths. Capture uses zero timeline advancement so the physics
samples retain their fixed-rate meaning.

## Expert, demonstrations, and LeRobot

```bash
./scripts/run-local.sh evaluate --policy expert --output runs/expert-eval --video
./scripts/run-local.sh audit --run runs/expert-eval
./scripts/run-local.sh collect --seed 10000 --episodes 10 --output runs/demos --video
./scripts/run-local.sh export --run runs/demos --dataset runs/lerobot-demos
./scripts/run-local.sh check-dataset --dataset runs/lerobot-demos
```

The expert follows Cartesian approach, descent, finger closure, lift, transfer,
lowering, release, retreat and settling phases. Bounded URDF IK solves five arm
joints; the sixth controls the moving jaw. Position drives, Coulomb friction,
gravity and finger contact carry the cube. There is no attachment joint, suction,
parenting, or object teleportation during an episode. `reset` is the only place
that sets cube poses directly.

The registered table, 4 cm blue wooden cube, 15×15 cm red target panel,
robot mount position and yaw, front camera pose, joint gains, speed/effort
limits, sampling bounds, and visual variation ranges are configured in
[configs/default.json](configs/default.json). Geometry uses metres, seconds and
radians. The wider sampling ranges have not yet been validated in physics.
The expert can see the cube and target poses.
SmolVLA only receives two RGB images, six measured joint angles and task text.

At reset, cube centres are sampled in a 10×8 cm rectangle:
X `[-0.064, 0.036]`, Y `[-0.044, 0.036]` metres. Target centres are sampled
in a 6×8 cm rectangle: X `[0.107, 0.167]`, Y `[0.015, 0.095]` metres.
These are local scene coordinates for both parallel slots. Entire objects stay
at least 1 cm inside the tabletop, and sampled pairs are rejected if the cube
footprint overlaps the target plus a 1 cm clearance. Orientations stay fixed.
The target remains stationary within an episode. Each result records its actual
`target_center_xy`; both the expert and independent audit use that position.
With `layout.swap_probability=0.5`, roughly half the episodes exchange the two
sampling regions: the cube starts in the panel's original region and the panel
starts in the cube's original region. The same tabletop and clearance checks
apply to both variants, and each episode records `layout_variant` (`default`
or `swapped`). The run summary reports success rates separately in `per_layout`.
Sampling is deterministic per seed. Set `layout.swap_probability=0` and remove
both `target.xy_min` and `target.xy_max` to use the fixed `target.center_xy` instead. Previous run archives
keep their own saved configuration and remain auditable.

The default layout loads the textured 3D geometry in
`assets/scenes/lerobot_table_07dec26_image/simulation_metric_cube40/scene.json`.
Its planar tabletop receives robot and cube shadows and matches the physical
support collider in size and position. Both cameras see the same geometry,
including perspective changes from the wrist camera. The front camera, robot
mount and object locations follow the registered source scene, shifted so the
tabletop is at 0.72 m. The wrist mount uses the source camera pose converted from
SAPIEN to USD camera axes. Front uses the exact registered rotation and OpenCV
intrinsics at 1280×720; wrist uses its calibrated intrinsics at 640×480.
A source-image plane behind the scanned geometry fills its outer pixel gaps.
Dataset export and diagnostic videos preserve each image size. The robot's world anchor uses the same yaw as IK;
reset checks that the physical base agrees with that pose. Camera names are
`front` and `wrist`, including recordings, policy messages and video export.

Collection keeps the cube blue. Only the explicit `evaluate-colors` benchmark
cycles red, green and blue. Collection varies the key light slightly around
350 with a nearly neutral tint. A broad 20° key light and stronger 1000 dome
fill brighten the background and produce soft, low-contrast table shadows.
The shared brightness scale is 0.5 for lights and the captured room texture.
The scanned context does not cast extra shadows from its uneven tabletop seam
or reflect the simulated robot over the captured room texture.
Cube and panel materials are nonmetallic, with `cube.roughness` set to 0.95
and `target.roughness` to 1.0. Robot plastic uses `robot.printed_roughness`
of 0.95 and a slightly muted `robot.printed_color` of [0.72, 0.72, 0.72].
Task text and exported labels match the selected color. For example, collect
1,000 episodes with seeds 10000–10999:

```bash
./scripts/run-local.sh collect --seed 10000 --episodes 1000 --output runs/demos-1000
./scripts/run-local.sh export --run runs/demos-1000 --dataset runs/lerobot-demos-1000
```

### Collect with two environments in one process

The initial joint pose is `robot.home_rad` in `configs/default.json`:
`[0.0752, -1.7752, 1.4177, 1.2167, 0.1488, 0.8]` radians, ordered as
shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper.
It applies to both single and parallel collection.

Expert collection supports `--num-envs 2` (the default remains 1):

```bash
ACCEPT_EULA=Y ./scripts/run-local.sh collect \
  --policy expert --num-envs 2 --seed 10050 --episodes 50 \
  --output "runs/demos-parallel-$(date +%Y%m%d-%H%M%S)"
```

This produces 50 episodes total, with seeds 10050–10099, in 25 batches.
One Isaac Sim application and one CPU physics world advance two scenes together.
Each scene has its own robot, objects, two cameras, contact filters, expert,
metrics and episode writer. Roots are separated by 20 m (beyond the cameras' 10 m
far planes) and belong to mutually filtered collision groups. Expert targets and
recorded physics positions remain in the original local scene coordinates.

Each batch starts and settles both scenes together. A completed scene holds its
last action while its batch mate finishes; a reset never interrupts an active
recorded episode. A final odd episode uses one slot. Both scenes share the same
dome and key light, with lighting selected by the first seed in the batch and
reported identically in both episode records. Cube sampling remains independent.
SmolVLA inference and evaluation continue to use one environment.

`run.json` records `num_envs`, environment origins, wall time, episode throughput,
GPU memory and process RSS/swap peaks. The existing `gpu-memory.jsonl` additionally
records process RSS/swap samples. Process RAM excludes child processes; GPU
samples include other GPU clients. Throughput and RAM use need measuring on the
actual host; two scenes do not imply a guaranteed twofold speedup.

Every episode first records lossless PNG images, the pre-action state, the actual
rate-limited joint target, timestamp, transition termination, and physics samples.
Successful collection episodes go into `successes/`; failures go into `failures/`
with the same diagnostics. Training export rejects evaluation runs and evaluation
seeds. Demonstration seeds start at 10000. Export uses the real `LeRobotDataset`
writer, saves episode/task metadata, and reads every frame back with the real
loader. Images are stored losslessly in the dataset; MP4s are optional diagnostics.
The original archive remains available in SI units. Exported state/actions use the
checkpoint calibration described below, with provenance alongside the dataset.

### Export successful episodes from several runs

`export --run` accepts one or more collection directories. It combines only
completed episodes in `successes/`; `pending/` and `failures/` are excluded.
Interrupted runs are supported. Duplicate seeds or source directories and
incompatible camera settings, control rates or joint adapters are rejected.
Different home poses and object placement ranges may be combined.
`course_provenance.json` retains all source run metadata and maps each exported
episode to its source directory, seed, configuration and layout.

For the three collected parts:

```bash
ACCEPT_EULA=Y ./scripts/export-demos.sh runs/lerobot-demos-three-parts
```

The destination must not exist. You can also select runs directly:

```bash
ACCEPT_EULA=Y ./scripts/run-local.sh export \
  --run runs/demos-50-20261220-224141 \
        runs/demos-parallel-20261220-231516 \
        runs/demos-part3-20261220-235725 \
  --dataset runs/lerobot-demos-three-parts
```

## Evaluate the pretrained policy

If the image's pinned PyTorch does not support the installed GPU (for example,
RTX 5060 Ti / `sm_120`), set `SO101_POLICY_WORKSPACE` when using `run-local.sh`.
It mounts that workspace's `.venv`, editable LeRobot source and standalone Python
interpreter read-only, and runs the policy worker with its Python. Isaac Sim
continues to use the container's simulator environment. The policy handshake
records actual Torch, CUDA and LeRobot versions in the run metadata.

```bash
ACCEPT_EULA=Y \
SO101_POLICY_WORKSPACE=/mnt/hdd_01/new_data/khoruzhaia_vi/lerobot-workspace \
./scripts/run-local.sh evaluate --policy smolvla \
  --policy-model runs/smolvla-89ep-20261221-022229/checkpoints/010000/pretrained_model \
  --output "runs/smolvla-gpu-eval-$(date +%Y%m%d-%H%M%S)"
```

```bash
./scripts/run-local.sh policy-smoke
./scripts/run-local.sh evaluate --policy smolvla --output runs/smolvla-eval --video
./scripts/run-local.sh audit --run runs/smolvla-eval
```

### One video of all episodes

After a run has finished, combine all completed episodes, including failures:

```bash
ACCEPT_EULA=Y ./scripts/run-local.sh montage \
  --run runs/smolvla-gpu-eval-20261221-032126 \
  --output runs/smolvla-all-episodes-x10.mp4 \
  --speed 10
```

The video places front and wrist cameras side by side, with `episode #N` at the
top left (numbering from 1), green `success` or red `fail` at the top right, and
the original `seed #N` at the bottom left. Episodes follow the run's seed order,
with successes and failures interleaved. `--run` accepts multiple directories;
their episodes are appended in the supplied directory order.

The default speedup is 10× at 30 output FPS, sampling frames from the accelerated
timeline. Timing rounds up to the nearest output frame per episode. Options
`--fps` and `--height` change output FPS and canvas height (default 720).
Completed episodes with zero frames receive a half-second `No recorded frames`
card. Incomplete `pending/` episodes are excluded. Camera images come from the
original PNG archives; individual `diagnostic.mp4` files are not required.
The JSON next to the MP4 maps episode numbers to runs, seeds, outcomes and video
offsets. Existing output files are never overwritten.

### Evaluate a local checkpoint

To evaluate a locally fine-tuned checkpoint, select its `pretrained_model`
directory. For the 20,000-step checkpoint created in the example above:

```bash
ACCEPT_EULA=Y GPU_INDEX=0 ./scripts/run-local.sh evaluate \
  --policy smolvla \
  --policy-model runs/smolvla-finetune-20261124-100439/checkpoints/020000/pretrained_model \
  --output runs/smolvla-finetune-eval --video
```

The evaluator loads the checkpoint locally and uses this project’s cached VLM
processor assets. `--policy-model` can point to any LeRobot SmolVLA
`pretrained_model` directory containing `config.json` and `model.safetensors`.

For a small color-robustness benchmark, `evaluate-colors` runs 15 fixed episodes:
five each with a red, green, or blue cube. It holds lighting and background color
at their defaults so the benchmark isolates cube color, and writes overall and
per-color success rates to `run.json`:

```bash
ACCEPT_EULA=Y GPU_INDEX=0 ./scripts/run-local.sh evaluate-colors \
  --policy smolvla \
  --policy-device cpu \
  --policy-model runs/smolvla-finetune-20261124-100439/checkpoints/020000/pretrained_model \
  --output runs/smolvla-color-benchmark --video
```

The fixed color benchmark seeds are separate from demonstration seeds and the
standard 20-seed evaluation protocol. The task instruction names the cube color
for each episode. Use a new output directory for each run.

The current image's PyTorch build lacks native kernels for RTX 50-series GPUs.
For those GPUs, add `--policy-device cpu` to run policy inference on the CPU;
Isaac Sim continues to use the GPU for simulation and rendering.

## Fine-tune SmolVLA from a local dataset

`scripts/train-smolvla.sh` trains from a local LeRobot dataset, disables Hub
uploads and W&B, and writes checkpoints under `runs/`. Set `LEROBOT_TRAIN_BIN`
and `SMOLVLA_BASE` to your local trainer executable and base checkpoint. The
script maps its `front` and `left_wrist` camera features to SmolVLA's camera inputs.

```bash
# Example repo-relative trainer and checkpoint paths; defaults to runs/lerobot-demos.
LEROBOT_TRAIN_BIN=.venv-lerobot/bin/lerobot-train \
SMOLVLA_BASE=models/smolvla_base \
./scripts/train-smolvla.sh

# Or choose a dataset, output directory and shorter trial explicitly.
LEROBOT_TRAIN_BIN=.venv-lerobot/bin/lerobot-train \
SMOLVLA_BASE=models/smolvla_base \
STEPS=2000 BATCH_SIZE=2 ./scripts/train-smolvla.sh \
  runs/lerobot-demos runs/smolvla-trial
```

The script refuses to overwrite an existing output directory. Set `STEPS`,
`BATCH_SIZE`, `NUM_WORKERS`, `SAVE_FREQ`, `LOG_FREQ`, or `DEVICE` to adjust the
run; `SMOLVLA_BASE`, `LEROBOT_TRAIN_BIN`, and `DATASET_DIR` can override the
machine-specific defaults. Additional `lerobot-train` options can be appended.
Training stores its Hugging Face model cache, temporary files, Torch, Triton,
and CUDA caches under `data/cache/lerobot-training/`. The large Arrow dataset
cache uses `data/cache/lerobot-training-datasets/`. These are on the project
volume rather than the system disk; the training dataset and checkpoints also
remain under the project. Container-created caches are kept separate to avoid
root-owned lock files when training as the host user.
For multiprocessing sockets, `TMPDIR` uses the short alias
`/tmp/so101-train-$UID`, which is a symlink to the project's training temporary
directory on HDD. This avoids Linux's UNIX socket path length limit.
Set `SO101_TMPDIR` to another short absolute alias if that name is already used.
The current `runs/lerobot-demos` dataset contains 10 episodes, suitable for
checking the training pipeline; use a larger set of successful, varied episodes
for meaningful adaptation.

The checkpoint is
[`Cache-SCA/smolvla_IsaacLab-SO101_pick_place_baseCaP_100epi_50ep`](https://huggingface.co/Cache-SCA/smolvla_IsaacLab-SO101_pick_place_baseCaP_100epi_50ep/tree/6c048c0a0574d88566cc83170341e5fd4306dae5).
Its training data came from a different IsaacLab scene. This module measures
transfer to the course scene. A zero success rate is a valid result; there is no
minimum SmolVLA SR and no fine-tuning or physical-robot calibration in this version.
The model-only smoke test uses synthetic images to check loading and finite
actions; it is not evidence of task success.

Simulator and policy run in separate processes and Python environments. The
simulator uses NVIDIA Isaac Sim 5.1.0.0 wheels in an isolated Python 3.11 environment,
with NumPy 1.26 and PyTorch 2.7.0 CUDA 12.6. The policy has a complete
hash-locked LeRobot 0.4.4 / Transformers 4.57.1 / PyTorch 2.7.1 CUDA 12.6 environment
with NumPy 2. They exchange bounded, pickle-free messages over a private Unix
socket. No service port is published. Inference uses only verified local files.
The simulator pauses during inference: 30 simulation seconds need not equal 30
wall-clock seconds. `gpu-memory.jsonl` samples total selected-device memory while
both processes are active; close unrelated GPU jobs before measuring memory.

The adapter follows the checkpoint contract:

| Property | Convention |
| --- | --- |
| Joint order | shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper |
| Environment action | six absolute joint-position targets, radians |
| Checkpoint state/action | per-joint affine calibrated units, **not degrees** |
| Conversion | `checkpoint = scale_per_radian * radians + offset`; inverse for actions |
| Gripper | angular sixth joint; same affine calibration, not a metre opening |
| Camera mapping | front → `camera1`; wrist → `camera2` |
| Third camera | absent; native SmolVLA skips it with `empty_cameras=0` |
| RGB | uint8 HWC → float32 CHW in [0,1], then native resizing/padding |
| Normalization | checkpoint preprocessor and postprocessor statistics |
| Rate | 10 Hz control, 120 Hz CPU PhysX |
| Chunking | checkpoint's 50 actions, queue reset before each episode |

The affine conversion is verified against both state and action columns of all
34,264 training frames, using their paired `radian_urdf0` columns. This establishes
the recorded numeric convention; it does not establish a calibration for any real
arm. The current public upstream collection-code URL returns 404, so the empirical
check is retained in [validation/calibration.json](validation/calibration.json).
FK also matches the recorded TCP positions across all frames within 3.4e-8 m,
confirming the public URDF joint zero convention. The source dataset revision and
its checksum are pinned. To reproduce:

```bash
# Inside the policy environment, or in a container with this entrypoint override:
docker run --rm --entrypoint /opt/policy/bin/python so101-course:0.1 scripts/check_calibration.py
```

## Fixed evaluation protocol

The 20 evaluation seeds are committed in `so101_lab/config.py`. Each reset samples
the cube and target XY positions from the configured rectangles, rejecting
overlapping placements. Object orientations remain fixed. Changing these ranges
changes the evaluation distribution; earlier success rates describe the earlier
saved configuration. Each episode has a 30-second simulation-time limit.
A success requires all of the following in this order:

1. The cube centre rises at least 0.02 m above its settled initial height.
2. The gripper opens and both finger-contact measurements clear.
3. All eight oriented cube corners lie within the target's XY boundaries; the
   lowest corner rests within 3 mm of the table surface.
4. Linear speed is at most 0.01 m/s and angular speed at most 0.1 rad/s for one
   uninterrupted second. Any violation resets the dwell timer.

The evaluator runs on every physics substep, including during a policy chunk.
It rejects a small lift, holding over the target, partial containment and brief
crossings. The expert gate additionally requires **20/20** and bilateral finger
contact evidence in every episode. Seeds are never removed after failure. A run
with infrastructure errors has `complete=false` and `success_rate=null`, rather
than inventing policy failures or silently shrinking the denominator.

Each run saves seeds, configuration and its hash, source revisions, code hash,
per-episode results, success count, denominator, SR, and memory samples. `audit`
recomputes the metric from saved physical state. Reusing an output directory is an
error. After modifying the scene, report results under the new configuration hash;
do not present a tuned seed subset as the fixed benchmark.

## Notebook and student projects

Open [notebooks/pick_and_place.ipynb](notebooks/pick_and_place.ipynb) in Jupyter on
the GPU host. It calls the exact same CLI using `scripts/run-local.sh`, displays the two
camera images, runs collection/export/evaluation, and reads the saved results.
The notebook is not a Google Colab environment: the Docker daemon and RTX renderer
must be on the machine running its kernel. Set `SO101_RUNNER=scripts/run-local.sh`
before starting Jupyter when you want it to use this checkout through the wrapper.

For a project, copy `configs/default.json` to `configs/project.json`, edit camera
poses, table layout, robot drives or task text, and pass
`--config configs/project.json` to simulator commands. The benchmark CLI enforces
the 4 cm cube, 15×15 cm target and 10 Hz checkpoint contract. If you introduce a
new task or robot, define a new evaluation protocol and adapter as well. Repeat
`check-kinematics`, `check-scene`, expert evaluation and dataset read-back after
changes. Robot mounting, camera alignment and control calibration matter even
when a model produces numerically valid actions.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Docker says permission denied | Follow Docker's post-install permission instructions; do not mount developer environments. |
| NVML error / unknown GPU error before Python starts | Check `nvidia-smi -i 0`. If that GPU works, try the explicit `SO101_GPU_MODE=direct` fallback above; this preserves the installed driver. |
| BuildKit gets 403 from NGC | Try `docker pull` of the exact digest from the Dockerfile, then `DOCKER_BUILDKIT=0 docker build --pull --no-cache -t so101-course:0.1 .` on Docker versions supporting the legacy builder. Registry/network access must work. |
| TLS/decryption/download error | Retry on a reliable connection; hashes remain mandatory. `--network=host` may help a misconfigured Docker bridge. Do not disable certificate or checksum verification. |
| Disk full | Provide space in Docker's data root and this checkout. Never prune other users' images or caches as part of setup. |
| CUDA/Vulkan initialization fails | Check the NVIDIA compatibility checker and driver version. An RTX GPU and working graphics libraries are required even for headless CPU physics. |
| `No adjacent samples found for interpolation` | Isaac 5.1 emits this during capture without advancing physics; NVIDIA confirms it is a logging issue ([upstream #403](https://github.com/isaac-sim/IsaacSim/issues/403)). Require the timing and moving-frame checks to pass. |
| Black/unavailable camera | Run `check-scene`, inspect the full simulator log, camera clipping planes and camera pose. |
| Policy returns invalid values | Inspect `policy.log`, the model revision, processor files and joint calibration. Invalid actions abort that episode. |
| Out of GPU memory | Close unrelated jobs, retain one environment and small cameras, inspect `gpu-memory.jsonl`. `--policy-device cpu` is diagnostic only and must be reported as a changed runtime. |
| No exported episodes | All collected demonstrations failed; inspect `failures/` and improve the expert/scene before collecting again. |
| `ERROR` with no SR | Read `run.json` and `episodes.json`. Execution errors are not a valid zero-SR evaluation. |

## Verification commands

```bash
# Runs with the course image; no local wheel setup is needed:
./scripts/run-local.sh test
# GPU acceptance, after building the image and fetching assets:
SO101_RUNNER=./scripts/run-local.sh ./scripts/acceptance.sh
```

`acceptance.sh` uses new output directories, checks scene/reset, requires the
expert's 20/20 gate, exports separate-seed demonstrations, reads the dataset,
evaluates SmolVLA on all 20 seeds, and audits both runs. Before release, repeat the
README on a fresh machine or isolated Docker daemon with an empty image store and
a fresh checkout/data directory. `--no-cache` rebuilds layers; it alone does not
prove the base image was downloaded into an empty store. Record the resulting
logs and memory measurements in the validation report.
