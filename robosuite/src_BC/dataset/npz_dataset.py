"""
Dataset loader for robosuite npz format data.
Data format: .npz files containing:
  - obs.npy: (N, D_obs) observations
  - act.npy: (N, D_act) actions
  - successful.npy: (N,) boolean success flags per episode
- 读取 robosuite 的 .npz 数据格式
- 自动检测 episode 边界
- 支持标准化的观测和动作

"""
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Optional, Union, List
from torch.utils.data import Dataset
from ipdb import set_trace as bp

from src_BC.dataset.dataset import create_sample_indices, sample_sequence
from src_BC.dataset.normalizer import LinearNormalizer


class NPZDataset(Dataset):
    """Dataset for loading robosuite npz format data."""
    
    def __init__(
        self,
        dataset_paths: Union[List[Path], Path],
        pred_horizon: int = 16,
        obs_horizon: int = 1,
        action_horizon: int = 8,
        data_subset: Optional[int] = None,
        predict_past_actions: bool = False,
        pad_after: bool = True,
    ):
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.obs_horizon = obs_horizon
        self.predict_past_actions = predict_past_actions
        
        # Convert single path to list
        if isinstance(dataset_paths, (str, Path)):
            dataset_paths = [Path(dataset_paths)]
        else:
            dataset_paths = [Path(p) for p in dataset_paths]
        
        # Load data from npz files
        all_obs = []
        all_act = []
        all_successful = []
        self.episode_ends = []
        
        for path in dataset_paths:
            data = np.load(path)
            obs = data['obs']
            act = data['act']
            successful = data['successful']
            
            all_obs.append(obs)
            all_act.append(act)
            all_successful.append(successful)
            
            # Find episode boundaries based on successful flags
            # Episodes are separated when success flag changes from False to True
            # or by detecting gaps in continuity
            ep_ends = self._detect_episode_boundaries(obs, successful)
            if len(self.episode_ends) > 0:
                # Offset by previous total length
                ep_ends = ep_ends + len(np.concatenate(all_obs[:-1]))
            self.episode_ends.extend(ep_ends)
        
        # Concatenate all data
        obs = np.concatenate(all_obs, axis=0)
        act = np.concatenate(all_act, axis=0)
        successful = np.concatenate(all_successful, axis=0)
        
        print(f"Loaded dataset: {obs.shape[0]} timesteps, {len(self.episode_ends)} episodes")
        
        # Limit to subset if specified
        if data_subset is not None and data_subset < len(self.episode_ends):
            end_idx = self.episode_ends[data_subset - 1]
            obs = obs[:end_idx]
            act = act[:end_idx]
            successful = successful[:end_idx]
            self.episode_ends = np.array(self.episode_ends[:data_subset])
        else:
            self.episode_ends = np.array(self.episode_ends)
        
        # Convert to torch tensors
        self.obs_dim = obs.shape[1]
        self.action_dim = act.shape[1]
        self.robot_state_dim = obs.shape[1]  # In robosuite, obs is typically robot state
        
        # Store as torch tensors
        self.train_data = {
            "obs": torch.from_numpy(obs).float(),
            "action": torch.from_numpy(act).float(),
            "successful": torch.from_numpy(successful).int(),
        }
        
        # Fit normalizer
        self.normalizer = LinearNormalizer()
        self.normalizer.fit(self.train_data)
        
        # Normalize the data to [-1, 1]
        for key in self.normalizer.keys():
            if key != "successful":  # Don't normalize success flags
                self.train_data[key] = self.normalizer(
                    self.train_data[key], key, forward=True
                )
        
        # Create sample indices
        pad_before = 0
        pad_after = self.obs_horizon - 1 if pad_after else 0
        self.indices = create_sample_indices(
            episode_ends=self.episode_ends,
            sequence_length=pred_horizon,
            pad_before=pad_before,
            pad_after=pad_after,
        )
        
        # Store metadata
        self.metadata = {
            "n_episodes": len(self.episode_ends),
            "n_samples": len(obs),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
        }
        
        self.n_samples = len(self.indices)
        print(f"Created {self.n_samples} samples (sequence_length={pred_horizon})")
    
    def _detect_episode_boundaries(self, obs: np.ndarray, successful: np.ndarray) -> List[int]:
        """
        Detect episode boundaries. 
        Simple heuristic: episodes end when successful flag is True.
        If no success flags, assume single episode.
        """
        episode_ends = []
        
        # Find where successful is True (episode ends)
        success_indices = np.where(successful == 1)[0]
        
        if len(success_indices) == 0:
            # If no success flags, assume the entire sequence is one episode
            episode_ends.append(len(obs))
        else:
            # Episodes end at success=True transitions
            episode_ends.extend((success_indices + 1).tolist())
        
        return episode_ends
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        (
            buffer_start_idx,
            buffer_end_idx,
            sample_start_idx,
            sample_end_idx,
            _,
        ) = self.indices[idx]
        
        # Get sample from train_data
        sample = sample_sequence(
            self.train_data,
            sequence_length=self.pred_horizon,
            buffer_start_idx=buffer_start_idx,
            buffer_end_idx=buffer_end_idx,
            sample_start_idx=sample_start_idx,
            sample_end_idx=sample_end_idx,
        )
        
        # For robosuite, we use "obs" as "robot_state"
        # This maintains compatibility with existing actor code
        sample["robot_state"] = sample["obs"]
        
        return sample

