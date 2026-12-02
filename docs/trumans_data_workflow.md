# TRUMANS Motion Data Creation Workflow

This document summarizes the workflow for creating new TRUMANS-derived robot motion datasets for `chip`.

The workflow connects three code/data locations:

- `~/workspace/trumans_utils/`: TRUMANS source data, SMPL-X clips, action annotations, visualization, and heightmap utilities.
- `~/workspace/GMR/`: SMPL-X to humanoid robot retargeting.
- `~/workspace/chip/`: final motion JSON dataset location and Motion Viewer validation.

## 0. Environment setup

Use an environment that has NumPy for TRUMANS utilities and the GMR environment for retargeting. If GMR has its own environment, use that for GMR commands.

```bash
# For TRUMANS utility/data inspection
cd ~/workspace/trumans_utils
conda activate chip

# For GMR retargeting, if a dedicated env exists
cd ~/workspace/GMR
conda activate gmr
```

If GMR is not installed yet:

```bash
cd ~/workspace/GMR
conda create -n gmr python=3.10 -y
conda activate gmr
pip install -e .
conda install -c conda-forge libstdcxx-ng -y
```

## 1. Understand source data

TRUMANS source motions are stored as per-sequence SMPL-X `.pkl` files plus global mapping arrays.

Important inputs:

```text
~/workspace/trumans_utils/data/smplx_result/
~/workspace/trumans_utils/data/seg_name.npy
~/workspace/trumans_utils/data/scene_flag.npy
~/workspace/trumans_utils/data/scene_list.npy
~/workspace/trumans_utils/data/bad_frames.npy
~/workspace/trumans_utils/data/betas.npy
~/workspace/trumans_utils/data/left_hand_pose.npy
~/workspace/trumans_utils/data/right_hand_pose.npy
~/workspace/trumans_utils/data/Actions-20251119T080331Z-1-001/Actions/
```

Inspect available prebuilt clip lists:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python - <<'PY'
import numpy as np
from pathlib import Path

for path in [
    Path('data/idle_clips.npy'),
    Path('data/idle_clips_strict.npy'),
    Path('data/idle_clips_verified.npy'),
]:
    clips = np.load(path, allow_pickle=True)
    print(path)
    print('  shape:', clips.shape)
    print('  first rows:', clips[:5])
PY
```

Clip list row format:

```text
[sequence_name, start_frame, end_frame, duration]
```

Example:

```text
['2023-01-14@22-06-10', 727, 948, 222]
```

## 2. Select clips

### 2.1 Use existing idle clip definitions

Use an existing `.npy` clip list directly:

```bash
# Raw idle clips
CLIP_NPY=~/workspace/trumans_utils/data/idle_clips.npy

# Strict idle clips
CLIP_NPY=~/workspace/trumans_utils/data/idle_clips_strict.npy

# Verified idle clips
CLIP_NPY=~/workspace/trumans_utils/data/idle_clips_verified.npy
```

### 2.2 Inspect action annotations

Action annotations are text files. Each file corresponds to one TRUMANS sequence, and each line has:

```text
start_frame<TAB>end_frame<TAB>action description
```

Summarize all action annotations:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/summarize_actions.py \
  data/Actions-20251119T080331Z-1-001/Actions
```

Save the summary as JSON-like terminal output:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/summarize_actions.py \
  data/Actions-20251119T080331Z-1-001/Actions \
  --json
```

### 2.3 Create a clip list for a specific interaction type

The current repository does not contain a finished action-to-clip-list extractor. The intended output is the same `.npy` row format used by idle clips:

```text
[sequence_name, start_frame, end_frame, duration]
```

Recommended command template once an extractor script exists:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/extract_action_clips.py \
  --actions-dir data/Actions-20251119T080331Z-1-001/Actions \
  --include "Sit down" \
  --match-mode exact \
  --min-duration 10 \
  --pad-before 0 \
  --pad-after 0 \
  --output data/sit_down_clips.npy \
  --summary-json output/sit_down_clips_summary.json
```

For substring matching:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/extract_action_clips.py \
  --actions-dir data/Actions-20251119T080331Z-1-001/Actions \
  --include "phone" \
  --match-mode contains \
  --min-duration 10 \
  --output data/phone_interaction_clips.npy \
  --summary-json output/phone_interaction_clips_summary.json
```

For regex matching:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/extract_action_clips.py \
  --actions-dir data/Actions-20251119T080331Z-1-001/Actions \
  --include "Pick up.*right hand" \
  --match-mode regex \
  --min-duration 10 \
  --output data/pick_up_right_hand_clips.npy \
  --summary-json output/pick_up_right_hand_clips_summary.json
```

Temporary inline version without a dedicated extractor script:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python - <<'PY'
import numpy as np
from pathlib import Path

ACTIONS_DIR = Path('data/Actions-20251119T080331Z-1-001/Actions')
OUTPUT = Path('data/sit_down_clips.npy')
TARGET = 'Sit down'
MIN_DURATION = 10
PAD_BEFORE = 0
PAD_AFTER = 0

clips = []
for txt_path in sorted(ACTIONS_DIR.glob('*.txt')):
    seq_name = txt_path.stem
    with txt_path.open('r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 3:
                parts = line.split(maxsplit=2)
            if len(parts) < 3:
                continue
            start_s, end_s, action = parts[0], parts[1], parts[2].strip()
            if action != TARGET:
                continue
            start = max(0, int(start_s) - PAD_BEFORE)
            end_inclusive = int(end_s) + PAD_AFTER
            duration = end_inclusive - start + 1
            if duration < MIN_DURATION:
                continue
            clips.append([seq_name, start, end_inclusive, duration])

clips = np.array(clips, dtype=object)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
np.save(OUTPUT, clips)
print(f'Saved {len(clips)} clips to {OUTPUT}')
print(clips[:10])
PY
```

## 3. Optional: visualize selected SMPL-X clips before retargeting

Visualize all raw idle clips:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/visualize_all_raw_clips.py \
  --smplx_model_path /home/jnli/workspace/DiffuseLoco/body_models/ \
  --output_dir output/raw_clips \
  --dry_run
```

Visualize strict idle clips:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/visualize_all_strict_clips.py \
  --smplx_model_path /home/jnli/workspace/DiffuseLoco/body_models/ \
  --output_dir output/strict_clips \
  --dry_run
```

Visualize clips for one scene UUID:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/visualize_scene_clips.py \
  --scene_name <SCENE_UUID> \
  --smplx_model_path /home/jnli/workspace/DiffuseLoco/body_models/ \
  --output_dir output/scene_clips \
  --dry_run
```

Visualize one SMPL-X interval directly:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/visualize_smplx_pyrender.py \
  data/smplx_result/<SEQUENCE_NAME>_smplx_results.pkl \
  --smplx_model_path /home/jnli/workspace/DiffuseLoco/body_models/ \
  --start_frame <START_FRAME> \
  --end_frame <END_FRAME_EXCLUSIVE> \
  --output_video output/check_<SEQUENCE_NAME>_<START>_<END>.mp4 \
  --visualize_objects \
  --visualize_voxels \
  --top_view
```

## 4. Retarget selected clips to Unitree G1 robot JSON

Use GMR's TRUMANS batch retargeting script.

Template:

```bash
cd ~/workspace/GMR
conda activate gmr
python scripts/batch_retarget_trumans.py \
  --npy_file ~/workspace/trumans_utils/data/<SELECTED_CLIPS>.npy \
  --smplx_folder ~/workspace/trumans_utils/data/smplx_result \
  --output_folder output/trumans_<DATASET_NAME> \
  --robot unitree_g1 \
  --seg_name_file ~/workspace/trumans_utils/data/seg_name.npy \
  --scene_flag_file ~/workspace/trumans_utils/data/scene_flag.npy \
  --scene_list_file ~/workspace/trumans_utils/data/scene_list.npy \
  --bad_frames_file ~/workspace/trumans_utils/data/bad_frames.npy \
  --betas_file ~/workspace/trumans_utils/data/betas.npy \
  --left_hand_pose_file ~/workspace/trumans_utils/data/left_hand_pose.npy \
  --right_hand_pose_file ~/workspace/trumans_utils/data/right_hand_pose.npy \
  --ik_damping 0.5 \
  --ik_max_iter 50 \
  --num_processes 1
```

Example for sitting clips:

```bash
cd ~/workspace/GMR
conda activate gmr
python scripts/batch_retarget_trumans.py \
  --npy_file ~/workspace/trumans_utils/data/sit_down_clips.npy \
  --smplx_folder ~/workspace/trumans_utils/data/smplx_result \
  --output_folder output/trumans_sit_down \
  --robot unitree_g1 \
  --num_processes 1
```

With IK-error splitting enabled:

```bash
cd ~/workspace/GMR
conda activate gmr
python scripts/batch_retarget_trumans.py \
  --npy_file ~/workspace/trumans_utils/data/<SELECTED_CLIPS>.npy \
  --smplx_folder ~/workspace/trumans_utils/data/smplx_result \
  --output_folder output/trumans_<DATASET_NAME> \
  --robot unitree_g1 \
  --check_ik_error \
  --ik_error_threshold 100.0 \
  --ik_damping 0.5 \
  --ik_max_iter 50 \
  --num_processes 1
```

Parallel retargeting:

```bash
cd ~/workspace/GMR
conda activate gmr
python scripts/batch_retarget_trumans.py \
  --npy_file ~/workspace/trumans_utils/data/<SELECTED_CLIPS>.npy \
  --output_folder output/trumans_<DATASET_NAME> \
  --robot unitree_g1 \
  --num_processes 8
```

## 5. Copy or sync retargeted JSON files into `chip`

Create a dataset folder under `chip/data/motions`:

```bash
cd ~/workspace/chip
mkdir -p chip/data/motions/trumans_<DATASET_NAME>
rsync -av --include='*.json' --exclude='*' \
  ~/workspace/GMR/output/trumans_<DATASET_NAME>/ \
  chip/data/motions/trumans_<DATASET_NAME>/
```

Example:

```bash
cd ~/workspace/chip
mkdir -p chip/data/motions/trumans_sit_down
rsync -av --include='*.json' --exclude='*' \
  ~/workspace/GMR/output/trumans_sit_down/ \
  chip/data/motions/trumans_sit_down/
```

## 6. Optional: clean GMR IK manifest files before copying

If `--check_ik_error` was enabled, GMR may produce manifest JSON files for split or failed clips. Remove those before using the dataset as motion data.

Template:

```bash
cd ~/workspace/GMR
conda activate gmr
python scripts/clean_manifests.py
```

If `scripts/clean_manifests.py` still has a hard-coded folder, update the folder in that script or use this inline cleanup:

```bash
cd ~/workspace/GMR
conda activate gmr
python - <<'PY'
import json
from pathlib import Path

folder = Path('output/trumans_<DATASET_NAME>')
count = 0
for path in folder.glob('*.json'):
    try:
        data = json.loads(path.read_text())
    except Exception:
        continue
    if isinstance(data, dict) and 'status' in data and 'split_files' in data:
        path.unlink()
        count += 1
print(f'Deleted {count} manifest files from {folder}')
PY
```

## 7. Optional: generate local heightmaps

Heightmaps are needed if the downstream policy uses local scene/terrain observations.

Generate a local heightmap `.npz` for one clip:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/extract_local_heightmap_voxel.py \
  data/smplx_result/<SEQUENCE_NAME>_smplx_results.pkl \
  --smplx_model_path /home/jnli/workspace/DiffuseLoco/body_models/ \
  --start_frame <START_FRAME> \
  --end_frame <END_FRAME_EXCLUSIVE> \
  --output_npz output/local_heightmaps/<SEQUENCE_NAME>_<START>_<END>_heightmap.npz \
  --output_video output/local_heightmaps/<SEQUENCE_NAME>_<START>_<END>_heightmap.mp4 \
  --visualize
```

Batch-generate local heightmaps from reference clip JSON filenames:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/batch_visualize_local_heightmap.py \
  --input_dir output/scene0_topview \
  --output_dir output/local_heightmaps \
  --smplx_dir data/smplx_result \
  --smplx_model_path /home/jnli/workspace/DiffuseLoco/body_models/ \
  --script_path scripts/extract_local_heightmap_voxel.py \
  --num_workers 1 \
  --visualize
```

Attach heightmaps to retargeted motion JSON files:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/add_heightmaps_to_motions.py
```

If using a new dataset folder, update `MOTION_DIR` and `HEIGHTMAP_DIR` in `scripts/add_heightmaps_to_motions.py`, or use a small wrapper that calls `process_motions()` with explicit paths.

Inline explicit path version:

```bash
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python - <<'PY'
from scripts.add_heightmaps_to_motions import process_motions

process_motions(
    motion_dir='/home/jnli/workspace/chip/chip/data/motions/trumans_<DATASET_NAME>',
    heightmap_dir='/home/jnli/workspace/trumans_utils/output/local_heightmaps',
)
PY
```

## 8. Validate generated motion data in Motion Viewer

Start the Motion Viewer:

```bash
cd ~/workspace/chip
conda run -n chip --no-capture-output python scripts/motion_viewer_server.py \
  --host 127.0.0.1 \
  --port 8765
```

Open:

```text
http://127.0.0.1:8765
```

Select the new dataset, for example:

```text
trumans_sit_down
trumans_phone_interaction
trumans_pick_up_right_hand
```

Check:

- robot pose and body alignment
- G1 mesh alignment
- scene UUID presence
- support-box detection for sitting clips
- object motion if present
- local heightmap visualization if attached
- frame count consistency
- quaternion order is `xyzw`
- world is Z-up

## 9. Final dataset quality checks

Count generated JSONs:

```bash
cd ~/workspace/chip
find chip/data/motions/trumans_<DATASET_NAME> -name '*.json' | wc -l
```

Check for manifest/failure JSONs:

```bash
cd ~/workspace/chip
grep -R '"status"\|"split_files"' -n chip/data/motions/trumans_<DATASET_NAME> || true
```

Check frame counts and required keys:

```bash
cd ~/workspace/chip
conda run -n chip --no-capture-output python - <<'PY'
import json
from pathlib import Path

motion_dir = Path('chip/data/motions/trumans_<DATASET_NAME>')
files = sorted(motion_dir.glob('*.json'))
print('files:', len(files))

bad = []
for path in files:
    data = json.loads(path.read_text())
    robot = data.get('robot', {})
    frames = robot.get('frames', [])
    if not frames or 'joint_order' not in robot or 'body_order' not in robot:
        bad.append(path.name)
    if robot.get('quat_order') != 'xyzw':
        print('non-xyzw quat order:', path.name, robot.get('quat_order'))

print('bad files:', len(bad))
for name in bad[:20]:
    print(' ', name)
PY
```

## 10. Recommended command sequence for a new interaction dataset

Example: create a `Sit down` dataset.

```bash
# 1. Extract clips from action annotations.
cd ~/workspace/trumans_utils
conda run -n chip --no-capture-output python scripts/extract_action_clips.py \
  --actions-dir data/Actions-20251119T080331Z-1-001/Actions \
  --include "Sit down" \
  --match-mode exact \
  --min-duration 10 \
  --output data/sit_down_clips.npy \
  --summary-json output/sit_down_clips_summary.json

# 2. Retarget clips to Unitree G1.
cd ~/workspace/GMR
conda activate gmr
python scripts/batch_retarget_trumans.py \
  --npy_file ~/workspace/trumans_utils/data/sit_down_clips.npy \
  --smplx_folder ~/workspace/trumans_utils/data/smplx_result \
  --output_folder output/trumans_sit_down \
  --robot unitree_g1 \
  --check_ik_error \
  --ik_error_threshold 100.0 \
  --ik_damping 0.5 \
  --ik_max_iter 50 \
  --num_processes 4

# 3. Copy output JSONs into chip.
cd ~/workspace/chip
mkdir -p chip/data/motions/trumans_sit_down
rsync -av --include='*.json' --exclude='*' \
  ~/workspace/GMR/output/trumans_sit_down/ \
  chip/data/motions/trumans_sit_down/

# 4. Validate in Motion Viewer.
cd ~/workspace/chip
conda run -n chip --no-capture-output python scripts/motion_viewer_server.py \
  --host 127.0.0.1 \
  --port 8765
```

## 11. Frame convention warning

TRUMANS clip arrays appear to use inclusive `end_frame` values:

```text
duration = end_frame - start_frame + 1
```

However, `smplx_to_robot.py` slices with Python semantics:

```python
frames[start_frame:end_frame]
```

So when extracting clips from action annotations, choose one convention explicitly:

1. Keep `end_frame` inclusive in the `.npy`, but update GMR to pass/use `end_frame + 1`.
2. Store `end_frame_exclusive = end_frame + 1` in the `.npy` used for GMR.

For consistency with existing `idle_clips.npy`, record the original annotation end in summaries, but pass exclusive end to GMR if exact final-frame inclusion matters.
