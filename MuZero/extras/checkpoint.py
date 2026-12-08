import glob
import os

import torch


# -- io ---------------------------------------------------------------


def save_model(trainer, iteration):
    models_dir = os.path.join(trainer.data_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"model_{iteration}.pth")
    torch.save(trainer.model.state_dict(), path)
    trainer.reporter.model_saved(path)


def save_checkpoint(trainer):
    ckpt_dir = os.path.join(trainer.data_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, "checkpoint.pth")
    torch.save(
        {
            "iteration": trainer.iteration,
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "game_count": trainer.game_count,
            "metrics": trainer.metrics.state(),
            "replay_buffer": trainer.replay_buffer.get_state(),
            "scheduler": trainer.scheduler.state(),
        },
        path,
    )
    trainer.reporter.checkpoint_saved(path)


def load_checkpoint(trainer, filename=None):
    if filename is None:
        filename = os.path.join(
            trainer.data_dir, "checkpoints", "checkpoint.pth"
        )
    if not os.path.exists(filename):
        trainer.reporter.no_checkpoint()
        return False
    checkpoint = torch.load(filename, map_location=trainer.device, weights_only=False)
    trainer.iteration = checkpoint["iteration"]
    trainer.model.load_state_dict(checkpoint["model_state_dict"])
    trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    trainer.game_count = checkpoint["game_count"]
    trainer.metrics.load_state(checkpoint["metrics"])
    trainer.replay_buffer.load_state(checkpoint["replay_buffer"])
    trainer.scheduler.load_state(checkpoint["scheduler"])
    trainer.reporter.checkpoint_loaded(filename)
    return True


def load_state_dict(path, map_location="cpu"):
    """从 .pth 文件读出模型权重。

    同时支持两种格式：
    - 完整的训练 checkpoint（含 model_state_dict / optimizer_state_dict ...）
    - 单纯由 ``torch.save(model.state_dict(), ...)`` 保存的 ``model_*.pth``
    """
    obj = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj["model_state_dict"]
    return obj


def find_latest_model(data_dir, map_location="cpu"):
    """找出 data_dir 下最新的、能真正读出来的模型文件。

    会同时搜索 ``checkpoints/`` 和 ``models/``，按修改时间从新到旧尝试。
    读到损坏文件（例如保存时被 Ctrl-C 打断而截断的 checkpoint）就跳过，
    返回 ``(path, state_dict)``；全部失败则返回 ``(None, None)``。
    """
    candidates = []
    for sub in ("checkpoints", "models"):
        candidates.extend(glob.glob(os.path.join(data_dir, sub, "*.pth")))
    candidates.sort(key=os.path.getmtime, reverse=True)
    for path in candidates:
        try:
            return path, load_state_dict(path, map_location=map_location)
        except Exception:
            print(f"Skipping unreadable file, trying the previous one: {path}")
            continue
    return None, None
