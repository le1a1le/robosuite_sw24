"""
Test Script for Trained BC Model

This script loads a trained BC model and evaluates it on the TwoArmPegInHole2 environment.
"""

import numpy as np
import torch
import torch.nn as nn
import robosuite
from robosuite.wrappers import GymWrapper
import logging
from robosuite.wrappers import  VisualizationWrapper,CustomObsActWrapper
from train_bc import DiffusionPolicy
logging.getLogger("robosuite").setLevel(logging.ERROR)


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


def load_bc_model(model_path, device='cpu'):
    ckpt = torch.load(model_path, map_location=device)
    policy_type = ckpt.get('policy_type', 'mlp')
    obs_dim = ckpt.get('obs_dim', None)
    act_dim = ckpt.get('act_dim', None)

    if policy_type == 'mlp':
        net = BCNetwork(obs_dim=obs_dim, act_dim=act_dim) 
    else:
        diff_cfg = ckpt.get('diff_cfg', {'T':20,'beta_start':1e-4,'beta_end':2e-2})
        net = DiffusionPolicy(
            obs_dim=obs_dim,
            act_dim=act_dim,
            T=diff_cfg.get('T',20),
            beta_start=diff_cfg.get('beta_start',1e-4),
            beta_end=diff_cfg.get('beta_end',2e-2),
        )
    net.load_state_dict(ckpt['model_state_dict'])
    net.eval()
    print(f"Loaded {policy_type} model from {model_path}")
    print(f"Training loss: {ckpt.get('train_loss','NA')}, Validation loss: {ckpt.get('val_loss','NA')}")
    return net.to(device), policy_type, obs_dim, act_dim


def run_evaluation(env, model, num_episodes=5, device='cpu', render=True, policy_type = 'mlp'):
    """
    Run evaluation of BC model on environment
    
    Args:
        env: Environment
        model: BC model
        num_episodes: Number of episodes to run
        device: Device to use for inference
        render: Whether to render the environment
    """
    
    success_count = 0
    total_reward = 0
    
    for ep in range(num_episodes):
        obs,_= env.reset()
        obs = np.asarray(obs, dtype=np.float32)
        done = False
        episode_reward = 0
        step = 0
        
        print(f"\n=== Episode {ep + 1}/{num_episodes} ===")
        
        while not done and step < 1000:
            # Convert observation to tensor
            obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)
            
            # Get action from model
            with torch.no_grad():
                if policy_type == 'mlp':
                    obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)
                    action = model(obs_tensor).cpu().numpy().flatten()
                else:
                    obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)
                    action = model.sample(obs_tensor, steps=None, eta=0.0).cpu().numpy().flatten()
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            obs = np.asarray(obs, dtype=np.float32)

            episode_reward += reward
            step += 1
            
            if render:
                env.render()
            
            # Check for success
            if hasattr(env.unwrapped, '_check_success') and env.unwrapped._check_success():
                print(f"  Success at step {step}!")
                success_count += 1
                break
        
        total_reward += episode_reward
        print(f"  Episode reward: {episode_reward:.2f}, Steps: {step}")
    
    success_rate = success_count / num_episodes
    avg_reward = total_reward / num_episodes
    
    print(f"\n=== Evaluation Results ===")
    print(f"Success rate: {success_rate * 100:.1f}% ({success_count}/{num_episodes})")
    print(f"Average reward: {avg_reward:.2f}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Test BC model')
    parser.add_argument('--model_path', type=str, default='robosuite/src_BC/saved/bc_model_best.pth',
                       help='Path to trained model')
    parser.add_argument('--obs_dim', type=int, default=60,
                       help='Observation dimension')
    parser.add_argument('--act_dim', type=int, default=7,
                       help='Action dimension')
    parser.add_argument('--num_episodes', type=int, default=10,
                       help='Number of episodes to run')
    parser.add_argument('--render', action='store_true', default=True,
                       help='Render the environment')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Create environment
    print("Creating environment...")
    controller_config = robosuite.load_composite_controller_config(controller="BASIC")
    # controller_config = robosuite.load_composite_controller_config(controller="robosuite/controllers/config/robots/default_RM75.json")
 
    
    # env = robosuite.make(
    #     "TwoArmPegInHole2",
    #     robots=["UR5e", "UR5e"],
    #     controller_configs=controller_config,
    #     env_configuration="opposed",
    #     gripper_types=["Robotiq85Gripper", "Robotiq85Gripper"],
    #     has_renderer=args.render,
    #     has_offscreen_renderer=False,
    #     use_camera_obs=False,
    #     reward_shaping=True,
    #     control_freq=20,
    # )
    env = robosuite.make(
        "Lift",
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=args.render,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        reward_shaping=True,
        control_freq=20,
    )

    # Wrap for compatibility
    # env = GymWrapper(env)
    env = VisualizationWrapper(env)
    # env = CustomObsActWrapper(env,directory="robosuite/src_BC/custom_human_demos")
    env = GymWrapper(env)
    print("obs keys:", list(env._observables.keys()))
    # print("obs dim (current):", env._observables.shape[0])
         
    


    print(f"Environment created. Observation space: {env.observation_spec}")
    print(f"Action space: {env.action_spec}")
    
    # Load model
    print(f"Loading BC model from {args.model_path}...")
    model, policy_type, ckpt_obs_dim, ckpt_act_dim = load_bc_model(args.model_path, device=args.device)
    
    # Run evaluation
    run_evaluation(env, model, num_episodes=args.num_episodes, 
                   device=args.device, render=args.render,policy_type=policy_type)
    
    env.close()


if __name__ == '__main__':
    main()

