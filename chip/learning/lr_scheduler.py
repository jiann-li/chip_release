from collections.abc import Mapping

import numpy as np


class AdaptiveKLScheduler:
    """Linear KL coef decay with soft brake and gentle feedback.

    Three zones based on EMA KL vs target_kl:
      1) KL < target - soft_zone: full linear decay.
      2) KL in [target - soft_zone, target]: decay smoothly slows (blend toward hold).
      3) KL > target: gently increase coef to push KL back down.

    feedback_gain controls how strongly the coef increases when KL > target.
    """

    def __init__(self, config, max_epochs):
        self.start_val = float(config.get("start_val", 0.1))
        self.end_val = float(config.get("end_val", 0.05))
        self.start_epoch = int(config.get("start_epoch", 0))
        self.end_epoch = int(config.get("end_epoch", max_epochs))
        self.target_kl = float(config.get("target_kl", 0.1))
        self.soft_zone_width = float(config.get("soft_zone_width", 0.2))
        self.feedback_gain = float(config.get("feedback_gain", 0.01))
        self.ema_alpha = float(config.get("ema_alpha", 0.9))
        self.min_coef = float(config.get("min_coef", min(self.start_val, self.end_val)))
        self.max_coef = float(config.get("max_coef", self.start_val * 2.0))

        self.current_coef = self.start_val
        self.ema_kl = None

    def _linear_coef(self, epoch):
        if epoch < self.start_epoch:
            return float(self.start_val)
        if epoch >= self.end_epoch:
            return float(self.end_val)
        if self.end_epoch == self.start_epoch:
            return float(self.end_val)
        progress = (epoch - self.start_epoch) / (self.end_epoch - self.start_epoch)
        return float(self.start_val + (self.end_val - self.start_val) * progress)

    def get_coef(self, epoch):
        linear_coef = self._linear_coef(epoch)

        if self.ema_kl is None:
            target_coef = linear_coef
        else:
            error = self.ema_kl - self.target_kl
            if error > 0:
                # KL above target: hold + gently increase coef
                target_coef = self.current_coef + self.feedback_gain * error
            elif error > -self.soft_zone_width:
                # Soft zone: blend between linear decay and hold
                blend = (error + self.soft_zone_width) / max(1e-8, self.soft_zone_width)
                target_coef = (1.0 - blend) * linear_coef + blend * self.current_coef
            else:
                # KL well below target: full linear decay
                target_coef = linear_coef

        self.current_coef = float(np.clip(target_coef, self.min_coef, self.max_coef))
        return float(self.current_coef)

    def update(self, observed_kl, epoch=None):
        if self.ema_kl is None:
            self.ema_kl = float(observed_kl)
        else:
            self.ema_kl = self.ema_alpha * self.ema_kl + (1.0 - self.ema_alpha) * float(observed_kl)

    def state_dict(self):
        return {"current_coef": self.current_coef, "ema_kl": self.ema_kl}

    def load_state_dict(self, state):
        self.current_coef = state.get("current_coef", self.current_coef)
        self.ema_kl = state.get("ema_kl", self.ema_kl)

    def get_stats(self):
        return {
            "coef": float(self.current_coef),
            "ema_kl": float(self.ema_kl) if self.ema_kl is not None else None,
        }


class CosineWarmupScheduler:
    def __init__(self, config):
        self.base_lr = float(config["learning_rate"])
        self.min_lr = float(config.get("min_lr", 1e-6))
        # Use scheduler_max_epochs if provided, else use max_epochs if it's reasonable (< 1e9), else default to 1000
        max_epochs = config.get("max_epochs", 1000)
        if max_epochs > 1e9:
            max_epochs = 10000  # Default fallback if max_epochs is effectively infinite
        self.max_epochs = int(config.get("scheduler_max_epochs", max_epochs))
        self.warmup_epochs = int(config.get("warmup_epochs", 0))

    def update(self, current_lr, entropy_coef, epoch, result=None, kl_dist=None):
        if epoch < self.warmup_epochs:
            # Linear warmup
            alpha = epoch / self.warmup_epochs
            new_lr = self.min_lr + (self.base_lr - self.min_lr) * alpha
        elif epoch < self.max_epochs:
            # Cosine decay
            progress = (epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            new_lr = self.min_lr + (self.base_lr - self.min_lr) * cosine_decay
        else:
            new_lr = self.min_lr

        return new_lr, entropy_coef


class LossCoefScheduler:
    def __init__(self, coef_config, max_epochs, warmup_steps=0):
        self.schedulers = {}
        self.adaptive_schedulers = {}  # Separately track adaptive schedulers
        self.current_epoch = 0
        for name, cfg in coef_config.items():
            # Support both dict-based config and legacy scalar values
            if isinstance(cfg, Mapping):
                schedule_type = cfg.get("name", "constant")
                if schedule_type == "linear":
                    start_val = cfg.get("start_val", 0.0)
                    end_val = cfg.get("end_val", 0.0)
                    start_epoch = cfg.get("start_epoch", 0)
                    end_epoch = cfg.get("end_epoch", max_epochs)

                    self.schedulers[name] = self._create_linear_scheduler(start_val, end_val, start_epoch, end_epoch)
                elif schedule_type == "adaptive":
                    adaptive = AdaptiveKLScheduler(cfg, max_epochs)
                    self.adaptive_schedulers[name] = adaptive
                    self.schedulers[name] = lambda epoch, _sched=adaptive: _sched.get_coef(epoch)
                elif schedule_type == "constant":
                    val = cfg.get("val", 0.0)
                    self.schedulers[name] = lambda _: float(val)
                else:
                    # Fallback
                    val = cfg.get("val", 0.0)
                    self.schedulers[name] = lambda _: float(val)
            else:
                # Handle legacy simplified config (e.g. key: float_value)
                self.schedulers[name] = lambda _, v=cfg: float(v)

    def _create_linear_scheduler(self, start_val, end_val, start_epoch, end_epoch):
        def scheduler(epoch):
            if epoch < start_epoch:
                return float(start_val)
            if epoch >= end_epoch:
                return float(end_val)
            if end_epoch == start_epoch:
                return float(end_val)
            progress = (epoch - start_epoch) / (end_epoch - start_epoch)
            return float(start_val + (end_val - start_val) * progress)

        return scheduler

    def update(self, loss_name, observed_value):
        """Feed an observed loss value to the adaptive scheduler (if any).

        Args:
            loss_name: Name of the loss (e.g. 'kl_loss').
            observed_value: The observed scalar loss value.
        """
        if loss_name in self.adaptive_schedulers:
            self.adaptive_schedulers[loss_name].update(observed_value, epoch=self.current_epoch)

    def get_coefs(self, epoch):
        self.current_epoch = int(epoch)
        return {name: scheduler(epoch) for name, scheduler in self.schedulers.items()}

    def state_dict(self):
        """Return serializable state for checkpointing."""
        return {name: sched.state_dict() for name, sched in self.adaptive_schedulers.items()}

    def load_state_dict(self, state):
        """Restore adaptive scheduler state from a checkpoint."""
        for name, sched_state in state.items():
            if name in self.adaptive_schedulers:
                self.adaptive_schedulers[name].load_state_dict(sched_state)

    def get_stats(self):
        stats = {}
        for name, scheduler in self.adaptive_schedulers.items():
            if hasattr(scheduler, "get_stats"):
                stats[name] = scheduler.get_stats()
        return stats
