"""
Behavior Cloning (BC) Training Script

This script loads demonstrations from custom_human_demos and trains a BC policy using supervised learning.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from glob import glob
import os
import json
from pathlib import Path
import argparse
import logging
import math
from typing import Optional
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DemonstrationDataset(Dataset):
    """
    Dataset class for loading demonstrations from npz files.
    """
    
    def __init__(self, demo_directory, transform=None,episode_success_only = False):
        """
        Args:
            demo_directory: Path to directory containing episode folders
            transform: Optional transform to apply to a sample
        """
        self.demo_directory = demo_directory
        self.transform = transform
        self.episode_success_only = episode_success_only
        
        # Load all demonstrations
        self.obs_list = []
        self.act_list = []
        
        logger.info(f"Loading demonstrations(episode-wise) from {demo_directory}")
        
        episode_dirs = sorted(
            d for d in (os.path.join(demo_directory, x) for x in os.listdir(demo_directory))
            if os.path.isdir(d)
        )
        for ep_dir in episode_dirs:
            # Load all npz files in this episode
            npz_files = sorted(glob(os.path.join(ep_dir, "obsact_*.npz")))
            if not npz_files:
                continue
            ep_obs,ep_act = [],[]
            ep_success = False
            
            for npz_file in npz_files:
                try:
                    data = np.load(npz_file, allow_pickle=True)
                    obs = data['obs']
                    act = data['act']    
                    succ = bool(data.get('successful', False))
                    ep_success = ep_success or succ
                    
                    # 统一展开为列表
                    if len(obs.shape) == 1:  # dtype=object 的一维容器
                        ep_obs.extend([o for o in obs])
                        ep_act.extend([a for a in act])
                    else:
                        ep_obs.extend([obs[i] for i in range(len(obs))])
                        ep_act.extend([act[i] for i in range(len(act))])
                except Exception as e:
                    logger.warning(f"[WARN] Failed to load {npz_file}: {e}")

            if len(ep_obs) == 0 or len(ep_act) == 0:
                continue

            # 可选：仅保留“整条 episode 至少一次成功”的演示
            if self.episode_success_only and not ep_success:
                logger.info(f"Skip episode (no success found): {ep_dir}")
                continue

            # 整条 episode 的所有片段都纳入训练（即使前面的分段 unsuccessful）
            self.obs_list.extend([np.array(o, dtype=np.float32) for o in ep_obs])
            self.act_list.extend([np.array(a, dtype=np.float32) for a in ep_act])

        logger.info(f"Loaded {len(self.obs_list)} state-action pairs")
        if len(self.obs_list) == 0:
            raise ValueError("No valid demonstrations found!")
    
    def __len__(self):
        return len(self.obs_list)
    
    def __getitem__(self, idx):
        obs = self.obs_list[idx].astype(np.float32)
        act = self.act_list[idx].astype(np.float32)
        
        if self.transform:
            obs = self.transform(obs)
            
        return obs, act

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.LongTensor):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return emb

class EpsilonModel(nn.Module):
    """
    预测噪声 ε 的 MLP：输入 [obs, x_t, t_embed]，输出与 action 同维度
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden_dims=[512, 512, 512], t_embed_dim=64):
        super().__init__()
        self.t_embed = SinusoidalPosEmb(t_embed_dim)
        in_dim = obs_dim + act_dim + t_embed_dim
        layers = []
        last = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers += [nn.Linear(last, act_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, obs, x_t, t):
        te = self.t_embed(t)
        inp = torch.cat([obs, x_t, te], dim=-1)
        return self.net(inp)

class DiffusionPolicy(nn.Module):
    """
    简化版 DDPM/可用DDIM采样：仅对单步动作做扩散（act_dim 维）
    """
    def __init__(self, obs_dim, act_dim, T=20, beta_start=1e-4, beta_end=2e-2, hidden_dims=[512,512,512]):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.T = T
        self.eps_model = EpsilonModel(obs_dim, act_dim, hidden_dims=hidden_dims)

        betas = torch.linspace(beta_start, beta_end, T)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        acp_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]], dim=0)
        self.register_buffer("alphas_cumprod_prev", acp_prev)

    def loss(self, obs, act):
        B = act.size(0)
        device = act.device
        t = torch.randint(0, self.T, (B,), device=device, dtype=torch.long)
        noise = torch.randn_like(act)
        sqrt_ac = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        sqrt_om = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        x_t = sqrt_ac * act + sqrt_om * noise
        pred_noise = self.eps_model(obs, x_t, t)
        return nn.MSELoss()(pred_noise, noise)

    @torch.no_grad()
    def sample(self, obs, steps: Optional[int] = None, eta: float = 0.0):
        """
        DDIM 采样（eta=0 为确定型），obs: [B, obs_dim]；返回动作: [B, act_dim]
        """
        device = obs.device
        T = steps if steps is not None else self.T
        x_t = torch.randn((obs.size(0), self.act_dim), device=device)
        for i in reversed(range(T)):
            t = torch.full((obs.size(0),), i, device=device, dtype=torch.long)
            beta_t = self.betas[i]
            alpha_t = self.alphas[i]
            ac_t = self.alphas_cumprod[i]
            ac_prev = self.alphas_cumprod_prev[i]
            sqrt_ac = torch.sqrt(ac_t)
            sqrt_om = torch.sqrt(1.0 - ac_t)

            pred_noise = self.eps_model(obs, x_t, t)
            x0 = (x_t - sqrt_om * pred_noise) / (sqrt_ac + 1e-8)

            if i > 0:
                if eta == 0.0:
                    # DDIM deterministic
                    x_t = torch.sqrt(ac_prev) * x0 + torch.sqrt(1 - ac_prev) * pred_noise
                else:
                    # DDPM-like with stochasticity
                    posterior_var = beta_t * (1 - ac_prev) / (1 - ac_t + 1e-8)
                    noise = torch.randn_like(x_t)
                    mean = torch.sqrt(ac_prev) * x0 + torch.sqrt(1 - ac_prev - posterior_var) * pred_noise
                    x_t = mean + torch.sqrt(posterior_var) * noise
            else:
                x_t = x0
        return x_t

class BCNetwork(nn.Module):
    """
    Behavior Cloning Neural Network
    """
    
    def __init__(self, obs_dim, act_dim, hidden_dims=[512, 512, 512]):
        super(BCNetwork, self).__init__()
        
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        
        # Build MLP layers
        layers = []
        input_dim = obs_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(input_dim, act_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, obs):
        return self.network(obs)


def train_bc_model(model, train_loader, val_loader, epochs=100, lr=1e-4, 
                   device='cuda', save_path='bc_model'):
    """
    Train the BC model
    
    Args:
        model: BCNetwork model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        epochs: Number of training epochs
        lr: Learning rate
        device: Device to use (cuda or cpu)
        save_path: Path to save the trained model
    """
    
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_count = 0
        
        for obs, act in train_loader:
            obs = obs.to(device)
            act = act.to(device)
            
            optimizer.zero_grad()
            pred_act = model(obs)
            loss = criterion(pred_act, act)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_count += 1
        
        avg_train_loss = train_loss / train_count if train_count > 0 else 0
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_count = 0
        
        with torch.no_grad():
            for obs, act in val_loader:
                obs = obs.to(device)
                act = act.to(device)
                
                pred_act = model(obs)
                loss = criterion(pred_act, act)
                
                val_loss += loss.item()
                val_count += 1
        
        avg_val_loss = val_loss / val_count if val_count > 0 else 0
        
        # Print progress
        if epoch % 10 == 0 or epoch == epochs - 1:
            logger.info(f"Epoch {epoch}/{epochs} - Train Loss: {avg_train_loss:.6f}, "
                       f"Val Loss: {avg_val_loss:.6f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
            }, f"{save_path}_best.pth")
            logger.info(f"Saved best model at epoch {epoch}")
    
    # Save final model
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': avg_train_loss,
        'val_loss': avg_val_loss,
    }, f"{save_path}_final.pth")
    logger.info(f"Training complete. Final model saved to {save_path}_final.pth")


def main():
    parser = argparse.ArgumentParser(description='Train Behavior Cloning model')
    parser.add_argument('--demo_dir', type=str, default='custom_human_demos',
                       help='Path to demonstration directory')
    parser.add_argument('--obs_dim', type=int, default=None,
                       help='Observation dimension (auto-detected if not specified)')
    parser.add_argument('--act_dim', type=int, default=7,
                       help='Action dimension (default: 7)')
    parser.add_argument('--batch_size', type=int, default=256,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[512, 512, 512],
                       help='Hidden layer dimensions')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='Validation split ratio')
    parser.add_argument('--save_path', type=str, default='robosuite/src_BC/saved/bc_model',
                       help='Path to save trained model')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (cuda or cpu)')
    parser.add_argument('--policy', type=str, default='diffusion', choices=['mlp','diffusion'],
                   help='BC policy type: mlp or diffusion')
    parser.add_argument('--diff_steps', type=int, default=20, help='Diffusion steps T')
    parser.add_argument('--beta_start', type=float, default=1e-4)
    parser.add_argument('--beta_end', type=float, default=2e-2)
    
    args = parser.parse_args()
    
    # Create dataset
    dataset = DemonstrationDataset(args.demo_dir)
    
    # Auto-detect observation dimension
    if args.obs_dim is None:
        sample_obs = dataset[0][0]
        obs_dim = len(sample_obs)
        logger.info(f"Auto-detected observation dimension: {obs_dim}")
    else:
        obs_dim = args.obs_dim
    
    # Split into train and validation sets
    dataset_size = len(dataset)
    val_size = int(args.val_split * dataset_size)
    train_size = dataset_size - val_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    logger.info(f"Train size: {train_size}, Validation size: {val_size}")
    
    # Create model
    if args.policy == 'mlp':
        model = BCNetwork(obs_dim, args.act_dim, args.hidden_dims)
    else:
        model = DiffusionPolicy(
            obs_dim=obs_dim, 
            act_dim=args.act_dim, 
            T=args.diff_steps, 
            beta_start=args.beta_start, 
            beta_end=args.beta_end, 
            hidden_dims=args.hidden_dims)
    logger.info(f"Model architecture:\n{model}")

    
    model = model.to(args.device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val = float('inf')
    for epoch in range(args.epochs):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for obs, act in train_loader:
            obs = obs.to(args.device)
            act = act.to(args.device)
            optimizer.zero_grad()
            if args.policy == 'mlp':
                pred = model(obs)
                loss = nn.MSELoss()(pred, act)
            else:
                loss = model.loss(obs, act)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item(); tr_n += 1
        tr_loss /= max(1,tr_n)

        model.eval()
        va_loss, va_n = 0.0, 0
        with torch.no_grad():
            for obs, act in val_loader:
                obs = obs.to(args.device)
                act = act.to(args.device)
                if args.policy == 'mlp':
                    pred = model(obs)
                    loss = nn.MSELoss()(pred, act)
                else:
                    loss = model.loss(obs, act)
                va_loss += loss.item(); va_n += 1
        va_loss /= max(1, va_n)

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            logger.info(f"Epoch {epoch}/{args.epochs} | Train {tr_loss:.6f} | Val {va_loss:.6f}")

        if va_loss < best_val:
            best_val = va_loss
            torch.save({
                'epoch': epoch,
                'policy_type': args.policy,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': tr_loss,
                'val_loss': va_loss,
                'obs_dim': obs_dim,
                'act_dim': args.act_dim,
                'diff_cfg': {
                    'T': args.diff_steps,
                    'beta_start': args.beta_start,
                    'beta_end': args.beta_end,
                } if args.policy == 'diffusion' else None
            }, f"{args.save_path}_best.pth")
            logger.info(f"Saved best model at epoch {epoch}")

    # 保存最终
    torch.save({
        'epoch': args.epochs,
        'policy_type': args.policy,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': tr_loss,
        'val_loss': va_loss,
        'obs_dim': obs_dim,
        'act_dim': args.act_dim,
        'diff_cfg': {
            'T': args.diff_steps,
            'beta_start': args.beta_start,
            'beta_end': args.beta_end,
        } if args.policy == 'diffusion' else None
    }, f"{args.save_path}_final.pth")


if __name__ == '__main__':
    main()

