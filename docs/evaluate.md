# Evaluation guide

Run the commands from the repository root on the host after pulling the demo assets and building the Docker image. [Quick start](../README.md#quick-start)

## Headless evaluation

Each command evaluates its pretrained policy on the bundled example scene for a total of 10 episodes across four environments.

```bash
# Scene navigation
./docker/docker_run.sh --headless scripts/test_navigation.sh --num-envs 4 --eval-episodes 10

# Cube relocation
./docker/docker_run.sh --headless scripts/test_locomanip.sh --num-envs 4 -- --eval_episodes 10
```

Each run writes its results to `outputs/<task-id>/<run>/task_eval/`. Read `*_summary.json` for the success rate and `*_episodes.csv` for individual episode outcomes.

## Recording

To record one episode, add `--video`, set the episode count to 1, and use the default single environment.

```bash
# Scene navigation
./docker/docker_run.sh --headless scripts/test_navigation.sh --video --eval-episodes 1

# Cube relocation
./docker/docker_run.sh --headless scripts/test_locomanip.sh --video -- --eval_episodes 1
```

Each run saves its recording to `outputs/<task-id>/<run>/videos/rl-video-episode-*.mp4`.
