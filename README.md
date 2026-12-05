# WT-UMI 2.0 tactile map

A tactile evidence layer on top of the WT-UMI Part 2 voxel map, plus a MuJoCo simulation that produces link-level tactile observations from a Unitree G1 probing a low tunnel with its arms. This is the map interface and sensing stage only. It does not optimize probing actions (TO/RL), control locomotion, or run on hardware.

## Layout and dependencies

```
WT-UMI-2/
  WT-UMI-2_rgbd2voxel/   visual mapping (sibling checkout, installed editable)
  tactile-map/           this project
```

- `wtumi-recon` (rgbd2voxel) is installed from `../WT-UMI-2_rgbd2voxel`. Its `EvidenceOccupancyGrid`, `load_occupancy` and scene YAML loader are used as-is; nothing in that repository is modified.
- `mjlab` comes from the team fork `wognl0402/unitree_rl_mjlab` at `4ce3a21` (`feature/tactile_arm`), which provides the G1 model and arm skin sensors.
- `mjviser` is pinned to 0.0.14. Newer versions pull `mujoco-core` 4.x, which overwrites the MuJoCo 3.16 files mjlab needs and crashes `mj_forward`.
- `open3d` is pinned below 0.20. The 0.20 Linux wheels need glibc 2.35, but PACE (RHEL 9) has 2.34; rgbd2voxel was validated on PACE with 0.19.

```bash
uv sync --python 3.12 --extra cu130 --extra test
```

## Run, watch and record

```bash
# 1. Simulate the scripted probes (about 20 s on the RTX 4060). Writes the map, a recording and metrics.
MUJOCO_GL=egl .venv/bin/python scripts/run_scripted_probe.py --output runs/demo

# 2. Watch it in the native MuJoCo viewer (needs a display; do not set MUJOCO_GL here).
.venv/bin/python scripts/view_probe.py runs/demo                       # replay, loops
.venv/bin/python scripts/run_scripted_probe.py --output runs/live --viewer   # or watch live while simulating

# 3. Render a 1080p60 video with a status panel (about 1 min).
MUJOCO_GL=egl .venv/bin/python scripts/render_video.py runs/demo       # runs/demo/probe_1080p60.mp4
```

The output directory must not exist. Other options:

- `--occupancy path/to/occupancy.npz` starts from an rgbd2voxel visual map of the same scene. Its grid must match the scene's `reconstruction`/`occupancy` settings.
- `--device cpu` runs without a GPU, about 5x slower than real time.
- `--snapshots` also writes a still-image summary.
- `--viewer-speed 2` plays the live viewer at 2x.

`render_video.py` takes `--fps 120`, `--speed 0.5` (slow motion), `--width/--height` and `--crf`.

Replay keys in the viewer:

| Key | Action |
|---|---|
| Space | Pause or resume |
| Right / Left | Jump forward or back 1 s |
| Up / Down | Double or halve the speed |
| Backspace | Restart |
| M | Show or hide the map cells |

The mouse controls are the standard MuJoCo ones.

| Output | Contents |
|---|---|
| `trajectory.npz` | Per control step: time, `qpos`, phase, probe, link forces, contacts and changed map cells. Replay and video need only this file and plain MuJoCo, so a cluster run can be watched elsewhere. |
| `tactile_layer.npz` | Tactile layer (`wtumi-tactile-evidence-v1`) on the visual grid |
| `events.npz` | Every loaded contact (time, link, position, surface normal, force, unexpected flag) and every unsensed contact |
| `projections.png` | Top/side/front projections of tactile free and occupied cells over ground truth |
| `tactile_cells.ply` | Tactile cell centres, green free and red occupied |
| `probe_1080p60.mp4` | Written by `render_video.py`: oblique and side views with the map growing, plus link forces, map counters and a probe timeline |
| `manifest.json` | Scene boxes, grid, settings, targets, per-probe logs, metrics, map summary and versions |

## Visual prior and unexpected contacts

The tactile layer can start from a visual map of the same scene, so touch is evaluated against what vision left unknown.

1. `scripts/run_vision_prior.py` renders RGB-D from the kneeling G1's head camera.
   - The robot and pose are the same as in the tactile simulation, in a ready pose with the forearms raised in front of the chest.
   - The camera is provisional: on the front of the head, about 30° below horizontal, with a 58° vertical field of view.
   - The robot looks around by turning its waist; the views come from the scene's `trajectory` (`head_yaw_degrees` sets the waist yaw, `-head_pitch_degrees` the waist pitch).
2. Robot pixels are masked to zero depth, so the robot's own arms occlude the camera (about 9% of each image). The space behind them stays unknown instead of being carved free.
3. The frames are written as an rgbd2voxel `wtumi-rgbd-sequence-v1`, and rgbd2voxel reconstructs them unmodified through a schema-3 run config. The output is a TSDF mesh, held-out evaluation and `occupancy.npz` on the scene grid.

```bash
MUJOCO_GL=egl .venv/bin/python scripts/run_vision_prior.py --output runs/vision_low_tunnel
MUJOCO_GL=egl .venv/bin/python scripts/run_scripted_probe.py --output runs/touch_with_vision \
    --occupancy runs/vision_low_tunnel/reconstruction/occupancy.npz
```

**Unexpected contacts.** A contact is unexpected when the map believed the touched material's location was empty: the cells half a voxel and one voxel behind the contact surface (against its normal) are both free and not occupied. The contact's own cell is deliberately not used. Contact points lie on surfaces, and the air cell in front of a seen surface is legitimately free.

**Hidden-glass test.** `scenes/low_tunnel_glass` is `low_tunnel` plus a glass panel at y = 0.72-0.74 m that the camera never sees. Build vision from `low_tunnel` and touch in `low_tunnel_glass`:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/run_scripted_probe.py --scene scenes/low_tunnel_glass \
    --occupancy runs/vision_low_tunnel/reconstruction/occupancy.npz --output runs/touch_glass_with_vision
```

The fifth probe, `right_forward_high`, pushes the right hand forward through space vision saw as free.

- In `low_tunnel` it completes without contact.
- In `low_tunnel_glass` its first contact, on the glass face, is flagged unexpected and the arm stops in that control step and retreats.
- The other four probes behave identically in both scenes.
- `projections.png` circles unexpected contacts, and `index.csv` gains `visual_layer`, `unexpected_stop` and `unexpected_contacts` columns.

On this scene the robot's self-occlusion lowers the fraction of its reachable workspace that vision sees as free from 55% (camera alone, rgbd2voxel's own rig capture of the same `scene.yaml`) to 48%.

## Running on PACE-ICE

The same scripts run headless on PACE. Simulate and render on a GPU node, then download the run directory. Replay and video work locally from `trajectory.npz`.

On PACE:

- Code lives in `~/projects/tactile-map`, next to `~/projects/WT-UMI-2_rgbd2voxel`. The relative dependency path is the same as locally.
- The environment, caches, logs and runs live on scratch, `/storage/ice1/5/0/$USER/tactile-map/`, because the environment alone is about 8 GB.
- `scripts/pace/pace_env.sh` sets these paths, loads `python/3.12.5` and selects EGL.

Local machine:

```bash
bash scripts/pace/sync_to_pace.sh            # copy source to PACE (one way, nothing remote is deleted); --dry-run to preview
bash scripts/pace/download_from_pace.sh --index                 # one-row-per-run summary table
bash scripts/pace/download_from_pace.sh --list                  # runs on PACE with total size
bash scripts/pace/download_from_pace.sh --files probe_<jobid>   # files of one run with sizes
bash scripts/pace/download_from_pace.sh probe_<jobid>           # summary only: manifest.json + plots
bash scripts/pace/download_from_pace.sh --what replay probe_<jobid>   # + trajectory.npz, then:
.venv/bin/python scripts/view_probe.py runs/pace/probe_<jobid>
```

Downloads are filtered so large experiment data stays on PACE unless you ask for it. `--what` takes a comma-separated choice:

| Choice | Files |
|---|---|
| `summary` (default) | `manifest.json` and `*.png` |
| `replay` | summary plus `trajectory.npz` (enough for `view_probe.py` and `render_video.py`) |
| `video` | summary plus `*.mp4` |
| `map` | summary plus `tactile_layer.npz`, `tactile_cells.ply` and `events.npz` |
| `all` | every file in the run |

`--include GLOB` adds files, `--max-size 20M` skips anything larger whatever was selected, and `--dry-run` previews the transfer.

To look at results without copying them, mount PACE's `runs/` read-only (needs `sudo apt install sshfs` once). Files are read over the network only when opened:

```bash
bash scripts/pace/mount_runs.sh              # runs/pace_mount -> PACE runs/ (read-only)
.venv/bin/python scripts/view_probe.py runs/pace_mount/probe_<jobid>
bash scripts/pace/mount_runs.sh unmount
```

Every probe run and every video render rebuilds `index.csv` in its runs directory: one row per run with the date, GPU, Slurm job, commit, probe outcomes, map metrics and size. The table is rebuilt from the manifests rather than appended to, so concurrent jobs cannot corrupt it. `download_from_pace.sh --index` fetches PACE's table (a few KB) and prints it. `python scripts/build_index.py runs --print` does the same for local runs.

PACE (`ssh pace`):

```bash
cd ~/projects/WT-UMI-2_rgbd2voxel && git pull      # keep the visual-mapping dependency current
cd ~/projects/tactile-map
bash scripts/pace/setup_env.sh                       # once, and again after pyproject.toml/uv.lock change
sbatch scripts/pace/probe_job.sbatch                 # GPU tests + scripted probe + 1080p60 video
squeue -u $USER                                      # job state
tail -f /storage/ice1/5/0/$USER/tactile-map/logs/tactile-probe-<jobid>.out
```

The job requests one GPU on a node with the `cuda13` feature. That excludes the AMD MI210/R9700 nodes and the CUDA 12 V100/RTX 6000 nodes, and matches the `cu130` PyTorch build. Arguments after the script name are passed to `run_scripted_probe.py`.

The SSH host `pace` uses connection sharing (`ControlMaster`, `ControlPersist 8h` in `~/.ssh/config`). Log in once with `ssh pace` (password and Duo), and later `ssh`/`rsync` calls reuse that connection. `ssh -O check pace` shows whether it is alive; `ssh -O exit pace` closes it.

## Map model

`TactileVoxelMap` keeps the rgbd2voxel grid conventions: a cubic grid of `resolution^3` cells over `[origin, origin + resolution * voxel_size)`, xyz axes, C order and floor indexing.

- **Visual layer:** read-only `free_count` and `hit_count` taken from an `EvidenceOccupancyGrid` or an `occupancy.npz`.
- **Tactile layer:** `tactile_hit_count`, `tactile_free_count` and sparse per-cell contact records (count, max force, last time, link, normal), saved separately so the visual file stays a valid v1 occupancy file.
- **Fused view:** occupied if any source has hit evidence, otherwise free if any source has free evidence, otherwise unknown. This is the same "occupied evidence wins" rule as rgbd2voxel. `source` is a bitmask: `RGBD = 1`, `TACTILE = 2`.
- **Contact:** `integrate_contact` marks the cells within `sigma_m` of a loaded contact occupied. It flags the contact as unexpected when its cell was free and not occupied. Cancelling the action is the caller's decision.
- **Sweep:** `integrate_sweep` marks free only the space a sensorized capsule actually occupied while it reported no contact. Each cell carries a 3x3x3 lattice of samples. The cell becomes free once all 27 samples have been inside some non-contacting capsule. Absence of contact never clears space outside the link.
- **Queries for planners and policies:** `state_at`, `source_at`, `unknown_mask`, `free_mask`, `distance_to_occupied` (Euclidean distance transform, recomputed lazily) and `local_crop`.

## Simulation

- **Scene:** `scenes/low_tunnel/scene.yaml` uses the rgbd2voxel scene schema; `scenes/low_tunnel_glass` adds a panel the camera never sees. The same file drives the visual capture (ours or rgbd2voxel's own) and gives the evaluation ground truth.
- **Robot:** the G1 has its floating base removed and kneels with its pelvis leaning 30 degrees, facing +Y.
  - It rests in a ready pose, with the forearms raised in front of the chest.
  - Body gravity compensation stands in for a gravity feed-forward term, so the PD arm tracks scripted targets.
  - A provisional `head_camera` on `torso_link` provides the visual prior.
- **Contact classes:**
  - *Sensed:* the eight arm capsules with skin in the tactile_arm branch (upper arm, forearm, wrist and hand on each side). They produce map evidence.
  - *Support:* the legs, which rest on the floor.
  - *Unsensed:* pelvis, torso and head. Their contacts with the environment are logged as violations and never written to the map.
- **Readout:** an extra contact sensor per sensed capsule reports position and normal, because the skin sensor does not expose the normal. Contacts below 0.5 N are ignored.
- **Scripted probe:** `sim/probe_script.py` is a test driver, not a probing policy.
  - Each probe first moves the hand, with minimum-jerk timing, to a pre-contact point in space expected to be free. It then advances in a straight line at 8 cm/s towards a goal beyond the expected surface, and holds there.
  - Joint targets come from warm-started damped least-squares IK, which ignores collisions.
  - The motion stops at a 20 N link force, or at an unexpected contact. The arm then retraces its path back to the ready pose.

## Checks

```bash
.venv/bin/python -m pytest -q          # CPU: map, fusion, rgbd2voxel compatibility, scene and ground truth
.venv/bin/python -m pytest -q -m sim   # mjlab simulation and capture: free-space probe, ceiling contact geometry,
                                       # visual prior, hidden-glass unexpected-contact stop
```
