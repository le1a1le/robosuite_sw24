import os
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import hydra
import numpy as np
import torch
import torch.distributed as dist
import wandb
from diffusers.optimization import get_scheduler
from omegaconf import DictConfig, OmegaConf
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm, trange

from src_BC.behavior import get_actor
from src_BC.behavior.base import Actor
from src_BC.common.earlystop import EarlyStopper
from src_BC.common.files import get_processed_paths, path_override
from src_BC.common.hydra import to_native
from src_BC.common.pytorch_util import dict_to_device
from src_BC.dataset.dataloader import FixedStepsDataloader
from src_BC.dataset.dataset import ImageDataset, StateDataset
from src_BC.eval.rollout import do_rollout_evaluation
from src_BC.gym import get_rl_env
from src_BC.models.ema import SwitchEMA

from wandb_osh.hooks import TriggerWandbSyncHook, _comm_default_dir
from datetime import timedelta


"""
robosuite BC DDP training entrypoint.

- Launch with torchrun, e.g.:
  torchrun --nproc_per_node=2 robosuite/src_BC/train/bc_ddp.py task=lift observation_type=state ...

Notes:
- Only rank0 does wandb init / eval / rollout / checkpoint saves.
"""

trigger_sync = TriggerWandbSyncHook(
    communication_dir=os.environ.get("WANDB_OSH_COMM_DIR", _comm_default_dir),
)

OmegaConf.register_new_resolver("eval", eval)


def ddp_setup():
    """
    Using torchrun so LOCAL_RANK / RANK / WORLD_SIZE are set automatically.
    """
    init_process_group(backend="nccl",timeout=timedelta(hours=2))
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def log_action_mse(log_dict, category, pred_action, gt_action):
    """
    pred_action / gt_action: (B, T, D)
    Historically D was 10 (Δpos3 + rot6d6 + gripper1) and sometimes multi-arm => D = N_arms * 10.
    We now also support 8D controller-input actions (Δpos_norm3 + quat_input4 + gripper1).
    """
    B, T, D = pred_action.shape

    # Infer per-arm action dim for logging
    if D % 10 == 0:
        per_dim = 10
    elif D % 8 == 0:
        per_dim = 8
    else:
        per_dim = D

    pred = pred_action.view(B, T, -1, per_dim)
    gt = gt_action.view(B, T, -1, per_dim)

    log_dict[f"action_sample/{category}_action_mse_error"] = torch.nn.functional.mse_loss(
        pred, gt
    )

    # Common: position
    if per_dim >= 3:
        log_dict[f"action_sample/{category}_action_mse_error_pos"] = (
            torch.nn.functional.mse_loss(pred[..., :3], gt[..., :3])
        )

    # Rotation + gripper depend on representation
    if per_dim == 10:
        # rot6d
        log_dict[f"action_sample/{category}_action_mse_error_rot"] = (
            torch.nn.functional.mse_loss(pred[..., 3:9], gt[..., 3:9])
        )
        log_dict[f"action_sample/{category}_action_mse_error_width"] = (
            torch.nn.functional.mse_loss(pred[..., 9], gt[..., 9])
        )
    elif per_dim == 8:
        # quat-input (not unit quat) / or quat physical delta
        log_dict[f"action_sample/{category}_action_mse_error_rot"] = (
            torch.nn.functional.mse_loss(pred[..., 3:7], gt[..., 3:7])
        )
        log_dict[f"action_sample/{category}_action_mse_error_width"] = (
            torch.nn.functional.mse_loss(pred[..., 7], gt[..., 7])
        )


def set_dryrun_params(cfg: DictConfig):
    """
    dryrun = True 适用于快速调试,使用5个样本,10个step per epoch
    """
    if cfg.dryrun:
        OmegaConf.set_struct(cfg, False)
        cfg.training.steps_per_epoch = 10 if cfg.training.steps_per_epoch != -1 else -1
        cfg.data.data_subset = 5
        cfg.data.dataloader_workers = 0
        cfg.training.sample_every = 1
        cfg.training.eval_every = 1

        if cfg.rollout.rollouts:
            cfg.rollout.every = 1
            cfg.rollout.loss_threshold = float("inf")

        cfg.wandb.mode = "disabled"
        OmegaConf.set_struct(cfg, True)


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


@hydra.main(config_path="../config", config_name="base")
def main(cfg: DictConfig):
    set_dryrun_params(cfg)
    OmegaConf.resolve(cfg)

    ddp_setup()
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    device = torch.device("cuda", local_rank)

    # Set seeds (slightly different per-rank for safety)
    if cfg.get("seed") is None:
        OmegaConf.set_struct(cfg, False)
        cfg.seed = np.random.randint(0, 2**32 - 1)
        OmegaConf.set_struct(cfg, True)
    seed = int(cfg.seed) + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if rank == 0:
        print(OmegaConf.to_yaml(cfg))
        print(f"[DDP] world_size={world_size}")

    env: Optional[object] = None

    # Dataset paths
    if cfg.data.data_paths_override is None:
        data_path = get_processed_paths(
            controller=to_native(cfg.control.controller),
            domain=to_native(cfg.data.environment),
            task=to_native(cfg.data.task),
            demo_source=to_native(cfg.data.demo_source),
            randomness=to_native(cfg.data.randomness),
            demo_outcome=to_native(cfg.data.demo_outcome),
            suffix=to_native(cfg.data.suffix),
        )
    else:
        data_path = path_override(cfg.data.data_paths_override)

    if rank == 0:
        print(f"Using data from {data_path}")

    dataset: Union[ImageDataset, StateDataset]
    if cfg.observation_type == "image":
        dataset = ImageDataset(
            dataset_paths=data_path,
            pred_horizon=cfg.data.pred_horizon,
            obs_horizon=cfg.data.obs_horizon,
            action_horizon=cfg.data.action_horizon,
            data_subset=cfg.data.data_subset,
            control_mode=cfg.control.control_mode,
            predict_past_actions=cfg.data.predict_past_actions,
            pad_after=cfg.data.get("pad_after", True),
            max_episode_count=cfg.data.get("max_episode_count", None),
            minority_class_power=cfg.data.get("minority_class_power", False),
            load_into_memory=cfg.data.get("load_into_memory", True),
        )
    elif cfg.observation_type == "state":
        dataset = StateDataset(
            dataset_paths=data_path,
            pred_horizon=cfg.data.pred_horizon,
            obs_horizon=cfg.data.obs_horizon,
            action_horizon=cfg.data.action_horizon,
            data_subset=cfg.data.data_subset,
            control_mode=cfg.control.control_mode,
            predict_past_actions=cfg.data.predict_past_actions,
            pad_after=cfg.data.get("pad_after", True),
            max_episode_count=cfg.data.get("max_episode_count", None),
            include_future_obs=cfg.data.include_future_obs,
        )
    else:
        raise ValueError(f"Unknown observation type: {cfg.observation_type}")

    # Split dataset (effective, after upsampling)
    train_size = int(len(dataset) * (1 - cfg.data.test_split))
    test_size = len(dataset) - train_size
    if rank == 0:
        print(f"Splitting dataset into {train_size} train and {test_size} test samples.")
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    # Fill cfg dims
    OmegaConf.set_struct(cfg, False)
    cfg.robot_state_dim = dataset.robot_state_dim
    cfg.action_dim = dataset.action_dim
    if cfg.observation_type == "state":
        cfg.parts_poses_dim = dataset.parts_poses_dim
    OmegaConf.set_struct(cfg, True)

    # Build actor
    actor: Actor = get_actor(cfg, device)
    actor.set_normalizer(dataset.normalizer)
    actor.to(device)
    actor = DDP(actor, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)

    # Update cfg with runtime dims
    OmegaConf.set_struct(cfg, False)
    cfg.data_path = [str(f) for f in data_path]
    cfg.n_episodes = len(dataset.episode_ends)
    cfg.n_samples = dataset.n_samples
    cfg.timestep_obs_dim = actor.module.timestep_obs_dim
    OmegaConf.set_struct(cfg, True)

    # Dataloaders
    train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=False)
    trainload_kwargs = dict(
        dataset=train_dataset,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.dataloader_workers,
        shuffle=False,
        sampler=train_sampler,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    )
    trainloader = (
        FixedStepsDataloader(**trainload_kwargs, n_batches=cfg.training.steps_per_epoch)
        if cfg.training.steps_per_epoch != -1
        else DataLoader(**trainload_kwargs)
    )

    # Eval only on rank0 => no DistributedSampler needed
    testload_kwargs = dict(
        dataset=test_dataset,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.dataloader_workers,
        shuffle=True,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    )
    testloader = (
        FixedStepsDataloader(
            **testload_kwargs,
            n_batches=max(int(round(cfg.training.steps_per_epoch * cfg.data.test_split)), 1),
        )
        if cfg.training.steps_per_epoch != -1
        else DataLoader(**testload_kwargs)
    )

    # Optimizers + schedulers
    opt_noise = torch.optim.AdamW(
        params=actor.module.actor_parameters(),
        lr=cfg.training.actor_lr,
        weight_decay=cfg.regularization.weight_decay,
    )
    lr_scheduler = get_scheduler(
        name=cfg.lr_scheduler.name,
        optimizer=opt_noise,
        num_warmup_steps=cfg.lr_scheduler.warmup_steps,
        num_training_steps=len(trainloader) * cfg.training.num_epochs,
    )

    optimizers = [("actor", opt_noise)]
    lr_schedulers = [lr_scheduler]

    if cfg.observation_type == "image":
        opt_encoder = torch.optim.AdamW(
            params=actor.module.encoder_parameters(),
            lr=cfg.training.encoder_lr,
            weight_decay=cfg.regularization.weight_decay,
        )
        lr_scheduler_encoder = get_scheduler(
            name=cfg.lr_scheduler.name,
            optimizer=opt_encoder,
            num_warmup_steps=cfg.lr_scheduler.encoder_warmup_steps,
            num_training_steps=len(trainloader) * cfg.training.num_epochs,
        )
        optimizers.append(("encoder", opt_encoder))
        lr_schedulers.append(lr_scheduler_encoder)

    # EMA
    ema = None
    if cfg.training.ema.use:
        ema = SwitchEMA(actor.module, cfg.training.ema.decay)
        ema.register()

    early_stopper = EarlyStopper(
        patience=cfg.early_stopper.patience,
        smooth_factor=cfg.early_stopper.smooth_factor,
    )
    config_dict = OmegaConf.to_container(cfg, resolve=True)

    # wandb only on rank0
    model_save_dir = None
    run = None
    starttime = now()
    if rank == 0:
        run = wandb.init(
            id=cfg.wandb.continue_run_id,
            name=cfg.wandb.name,
            resume=None if cfg.wandb.continue_run_id is None else "allow",
            project=cfg.wandb.project,
            entity=cfg.wandb.get("entity"),
            config=config_dict,
            mode=cfg.wandb.mode,
            notes=cfg.wandb.notes,
        )
        wandb.config.update(config_dict)
        wandb.summary["start_time"] = starttime

        model_save_dir = Path(cfg.training.model_save_dir) / wandb.run.name
        model_save_dir.mkdir(parents=True, exist_ok=True)

        # dataset stats
        train_size_eff = int(dataset.n_samples * (1 - cfg.data.test_split))
        test_size_eff = dataset.n_samples - train_size_eff
        wandb.summary.update(
            {
                "num_samples_train": train_size_eff,
                "num_samples_test": test_size_eff,
                "num_episodes_train": int(len(dataset.episode_ends) * (1 - cfg.data.test_split)),
                "num_episodes_test": int(len(dataset.episode_ends) * cfg.data.test_split),
                "dataset_metadata": dataset.metadata,
            }
        )
        print(f"Run name: {run.name}")
        print(f"Run storage location: {run.dir}")
        print(f"Job started at: {starttime}")

    # Sync all ranks before training
    dist.barrier()

    # Train loop state (rank0 authoritative for eval / checkpoint stats)
    best_test_loss = float("inf")
    test_loss_mean = float("inf")
    best_success_rate = 0.0
    prev_best_success_rate = 0.0
    global_step = 0
    early_stop = False

    pbar_desc = f"Epoch ({cfg.task}, {cfg.observation_type}{f', {cfg.vision_encoder.model}' if cfg.observation_type == 'image' else ''})"
    tglobal = trange(
        cfg.training.start_epoch,
        cfg.training.num_epochs,
        initial=cfg.training.start_epoch,
        total=cfg.training.num_epochs,
        desc=pbar_desc if rank == 0 else f"Epoch (rank={rank})",
        disable=(rank != 0),
    )

    for epoch_idx in tglobal:
        epoch_loss = []
        test_loss = []

        epoch_log = {"epoch": epoch_idx}
        train_losses_log = defaultdict(list)

        actor.train()
        train_sampler.set_epoch(epoch_idx)

        tepoch = tqdm(
            trainloader,
            desc=f"Training (rank={rank}, local_rank={local_rank})",
            leave=False,
            disable=(rank != 0),
            total=len(trainloader),
        )

        for batch in tepoch:
            for _, opt in optimizers:
                opt.zero_grad()

            batch = dict_to_device(batch, device)
            loss, losses_log = actor.module.compute_loss(batch)
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                actor.parameters(),
                max_norm=1.0 + 1e3 * (1 - cfg.training.clip_grad_norm),
            )

            for (_, opt), scheduler in zip(optimizers, lr_schedulers):
                opt.step()
                scheduler.step()

            if ema is not None:
                ema.update()

            loss_cpu = float(loss.item())
            epoch_loss.append(loss_cpu)
            train_losses_log["grad_norm"].append(float(grad_norm.item()))
            for k, v in losses_log.items():
                train_losses_log[k].append(float(v))

            # Only rank0 logs steps to wandb (optional: can be noisy)
            if rank == 0:
                step_log = {
                    "batch_loss": loss_cpu,
                    "grad_norm": float(grad_norm.item()),
                    **{k: float(v) for k, v in losses_log.items()},
                }
                for name, opt in optimizers:
                    step_log[f"{name}_lr"] = opt.param_groups[0]["lr"]
                wandb.log(step_log, step=global_step)

            global_step += 1
            tepoch.set_postfix(loss=loss_cpu)

        tepoch.close()

        epoch_log["epoch_loss"] = float(np.mean(epoch_loss)) if epoch_loss else float("nan")
        for k, v in train_losses_log.items():
            epoch_log[f"train_{k}"] = float(np.mean(v)) if v else float("nan")

        # Eval / rollout / checkpoint only on rank0
        if cfg.training.eval_every > 0 and (epoch_idx + 1) % cfg.training.eval_every == 0 and rank == 0:
            actor.eval()

            if ema is not None:
                ema.apply_shadow()

            eval_losses_log = defaultdict(list)
            test_tepoch = tqdm(testloader, desc="Validation", leave=False)
            for test_batch in test_tepoch:
                with torch.no_grad():
                    test_batch = dict_to_device(test_batch, device)
                    test_loss_val, losses_log = actor.module.compute_loss(test_batch)
                    test_loss_cpu = float(test_loss_val.item())
                    test_loss.append(test_loss_cpu)
                    test_tepoch.set_postfix(loss=test_loss_cpu)
                    for k, v in losses_log.items():
                        eval_losses_log[k].append(float(v))
            test_tepoch.close()

            epoch_log["test_epoch_loss"] = test_loss_mean = float(np.mean(test_loss)) if test_loss else float("nan")
            for k, v in eval_losses_log.items():
                epoch_log[f"test_{k}"] = float(np.mean(v)) if v else float("nan")

            # Rollout gating (match bc_robosuite.py semantics)
            metric_name = cfg.early_stopper.get("metric", "val_loss")
            should_rollout = (
                cfg.rollout.rollouts
                and (epoch_idx + 1) % cfg.rollout.every == 0
                and (metric_name == "success_rate" or test_loss_mean < cfg.rollout.loss_threshold)
            )

            current_success_rate = None
            if should_rollout:
                if env is None:
                    env = get_rl_env(
                        cfg.training.gpu_id,
                        task=cfg.rollout.task,
                        num_envs=cfg.rollout.num_envs,
                        randomness=cfg.rollout.randomness,
                        observation_space=cfg.observation_type,
                        resize_img=False,
                        act_rot_repr=cfg.control.act_rot_repr,
                        action_type=cfg.control.control_mode,
                        parts_poses_in_robot_frame=cfg.rollout.parts_poses_in_robot_frame,
                        headless=True,
                        verbose=True,
                    )

                best_success_rate, current_success_rate = do_rollout_evaluation(
                    config=cfg,
                    env=env,
                    save_rollouts_to_file=cfg.rollout.save_rollouts,
                    save_rollouts_to_wandb=False,
                    actor=actor.module,
                    best_success_rate=best_success_rate,
                    epoch_idx=epoch_idx,
                )

            # Save dict (rank0 only)
            assert model_save_dir is not None
            save_dict = {
                "model_state_dict": actor.module.state_dict(),
                "best_test_loss": best_test_loss,
                "best_success_rate": best_success_rate,
                "epoch": epoch_idx,
                "global_step": global_step,
                "config": OmegaConf.to_container(cfg, resolve=True),
            }
            for (name, opt), scheduler in zip(optimizers, lr_schedulers):
                save_dict[f"{name}_optimizer_state_dict"] = opt.state_dict()
                save_dict[f"{name}_scheduler_state_dict"] = scheduler.state_dict()

            if cfg.training.store_best_test_loss_model and test_loss_mean < best_test_loss:
                best_test_loss = test_loss_mean
                save_path = str(model_save_dir / "actor_chkpt_best_test_loss.pt")
                torch.save(save_dict, save_path)
                wandb.save(save_path)

            if cfg.training.store_best_success_rate_model and best_success_rate > prev_best_success_rate:
                prev_best_success_rate = best_success_rate
                save_path = str(model_save_dir / "actor_chkpt_best_success_rate.pt")
                torch.save(save_dict, save_path)
                wandb.save(save_path)

            if cfg.training.checkpoint_interval > 0 and (epoch_idx + 1) % cfg.training.checkpoint_interval == 0:
                save_path = str(model_save_dir / f"actor_chkpt_{epoch_idx}.pt")
                torch.save(save_dict, save_path)
                wandb.save(save_path)

            if cfg.training.sample_every > 0 and (epoch_idx + 1) % cfg.training.sample_every == 0:
                with torch.no_grad():
                    train_sampling_batch = dict_to_device(next(iter(trainloader)), device)
                    pred_action = actor.module.action_pred(train_sampling_batch)
                    gt_action = actor.module.normalizer(train_sampling_batch["action"], "action", forward=False)
                    log_action_mse(epoch_log, "train", pred_action, gt_action)

                    val_sampling_batch = dict_to_device(next(iter(testloader)), device)
                    pred_action = actor.module.action_pred(val_sampling_batch)
                    gt_action = actor.module.normalizer(val_sampling_batch["action"], "action", forward=False)
                    log_action_mse(epoch_log, "val", pred_action, gt_action)

            if ema is not None:
                ema.restore()

            # Early stopper metric selection (match bc_robosuite.py)
            metric_value = None
            if metric_name in (None, "val_loss", "test_loss", "test_epoch_loss"):
                metric_value = float(test_loss_mean)
            elif metric_name == "success_rate":
                if current_success_rate is None:
                    raise ValueError(
                        "early_stopper.metric == 'success_rate' 需要在验证阶段触发 rollout 才能得到 success_rate。"
                        "请确保 cfg.rollout.rollouts=true 且 cfg.rollout.every 与 cfg.training.eval_every 配置合理。"
                    )
                metric_value = -float(current_success_rate)
            else:
                raise ValueError(f"Unsupported early_stopper.metric: {metric_name}")

            early_stop = early_stopper.update(metric_value)
            epoch_log["early_stopper/counter"] = early_stopper.counter
            epoch_log["early_stopper/best_loss"] = early_stopper.best_loss
            epoch_log["early_stopper/ema_loss"] = early_stopper.ema_loss
            epoch_log["early_stopper/metric_name"] = str(metric_name)
            epoch_log["early_stopper/metric_value"] = float(metric_value)

        # Sync: early_stop decision from rank0 to all ranks
        stop_tensor = torch.tensor(1 if (early_stop and rank == 0) else 0, device=device, dtype=torch.int32)
        dist.broadcast(stop_tensor, src=0)
        should_stop = bool(stop_tensor.item())

        # End-of-epoch logging on rank0
        if rank == 0:
            wandb.log(epoch_log, step=global_step)
            tglobal.set_postfix(
                time=now(),
                loss=epoch_log.get("epoch_loss", float("nan")),
                test_loss=test_loss_mean,
                best_success_rate=best_success_rate,
                stopper_counter=early_stopper.counter,
            )

            if cfg.wandb.mode == "offline" and (epoch_idx % cfg.wandb.get("osh_sync_interval", 1)) == 0:
                trigger_sync()

        if should_stop:
            if rank == 0:
                print(
                    f"Early stopping at epoch {epoch_idx} (metric={cfg.early_stopper.get('metric','val_loss')}) "
                    f"as it did not improve for {early_stopper.patience} evals."
                )
            break

        # Barrier to keep epochs aligned
        dist.barrier()

    if rank == 0:
        wandb.finish()
    destroy_process_group()


if __name__ == "__main__":
    main()
