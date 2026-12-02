from collections import defaultdict

import torch
import torch.distributed as dist
from rl_games.algos_torch import torch_ext
from rl_games.common.algo_observer import AlgoObserver


class IsaacAlgoObserver(AlgoObserver):
    """Log statistics from the environment along with the algorithm running stats."""

    def __init__(self):
        pass

    def after_init(self, algo):
        self.algo = algo
        self.mean_scores = torch_ext.AverageMeter(1, self.algo.games_to_track).to(self.algo.ppo_device)
        self.ep_infos = []
        self.success_counts = {}
        self.pending_success_counts = {}
        self.direct_info = {}
        self.writer = self.algo.writer

    def process_infos(self, infos, done_indices):
        if not isinstance(infos, dict):
            classname = self.__class__.__name__
            raise ValueError(f"{classname} expected 'infos' as dict. Received: {type(infos)}")
        if "log" in infos:
            self.ep_infos.append(infos["log"])
        # SR uses finished-episode counts, never a stale log on a zero-done step.
        if len(done_indices) > 0:
            counts = infos.get("episode_success_counts")
            if counts is None:
                # Other environments may still supply only reset-batch means.
                count = len(done_indices)
                counts = {
                    name: (float(value) * count, count)
                    for name, value in infos.get("log", {}).items()
                    if self._is_success_metric(name)
                }
            self._merge_success_counts(self.pending_success_counts, counts)
        # log other variables directly
        if len(infos) > 0 and isinstance(infos, dict):  # allow direct logging from env
            self.direct_info = {}
            for k, v in infos.items():
                # only log scalars
                if isinstance(v, float) or isinstance(v, int) or (isinstance(v, torch.Tensor) and len(v.shape) == 0):
                    self.direct_info[k] = v

    def after_clear_stats(self):
        # clear stored buffers
        self.mean_scores.clear()

    @staticmethod
    def _is_success_metric(name):
        return name.endswith(("/success_rate", "_success_rate", "/completion_rate"))

    @staticmethod
    def _merge_success_counts(destination, source):
        """Sum success counts and episode counts before dividing."""
        for name, (successes, episodes) in source.items():
            previous_successes, previous_episodes = destination.get(name, (0, 0))
            destination[name] = (previous_successes + successes, previous_episodes + episodes)

    def after_steps(self):
        """Merge episode counts on every rank at the end of the rollout.

        after_print_stats only runs on rank zero. Collect here so other ranks also
        participate, including ranks with zero finished episodes or different tasks.
        """
        rank_counts = [self.pending_success_counts]
        if self.algo.multi_gpu and dist.is_initialized():
            rank_counts = [None] * dist.get_world_size()
            dist.all_gather_object(rank_counts, self.pending_success_counts)
        if self.algo.global_rank == 0:
            for counts in rank_counts:
                self._merge_success_counts(self.success_counts, counts)
        else:
            self.ep_infos.clear()
        self.pending_success_counts.clear()

    def after_print_stats(self, frame, epoch_num, total_time):
        # Keep the existing aggregation for metrics outside the SR fix.
        if self.ep_infos:
            ep_info = defaultdict(list)
            for info in self.ep_infos:
                for key, value in info.items():
                    if self._is_success_metric(key):
                        continue
                    if not isinstance(value, torch.Tensor):
                        value = torch.Tensor([value])
                    if len(value.shape) == 0:
                        value = value.unsqueeze(0)
                    ep_info[key].append(value)
            for key in ep_info:
                value = torch.mean(torch.cat(ep_info[key]))
                self.writer.add_scalar(key, value, epoch_num)
            self.ep_infos.clear()

        self._merge_success_counts(self.success_counts, self.pending_success_counts)
        self.pending_success_counts.clear()
        for name, (successes, episodes) in self.success_counts.items():
            if episodes > 0:
                self.writer.add_scalar(name, successes / episodes, epoch_num)
        self.success_counts.clear()

        # log scalars from env information
        for k, v in self.direct_info.items():
            self.writer.add_scalar(f"{k}/frame", v, frame)
            self.writer.add_scalar(f"{k}/iter", v, epoch_num)
            self.writer.add_scalar(f"{k}/time", v, total_time)
        # log mean reward/score from the env
        if self.mean_scores.current_size > 0:
            mean_scores = self.mean_scores.get_mean()
            self.writer.add_scalar("scores/mean", mean_scores, frame)
            self.writer.add_scalar("scores/iter", mean_scores, epoch_num)
            self.writer.add_scalar("scores/time", mean_scores, total_time)
