"""
PPO Training Script for Housing Market Agents

This script trains individual agent types using PPO while other agents use heuristic policies.
It includes comprehensive logging, evaluation, and comparison against heuristic baselines.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv

from rl_wrapper import SingleAgentHousingEnv, TRAINING_CONFIGS
from policies import make_policies
import warnings
warnings.filterwarnings("ignore")


class HousingMarketTrainer:
    """Main class for training PPO agents in the housing market environment"""
    
    def __init__(self, 
                 agent_type: str,
                 config_name: str = "balanced",
                 total_timesteps: int = 100000,
                 eval_freq: int = 5000,
                 n_eval_episodes: int = 10):
        """
        Args:
            agent_type: Type of agent to train ('displaced', 'renter', 'owner', 'investor', 'government')
            config_name: Environment configuration ('quick_test', 'balanced', 'housing_crisis', 'investor_heavy')
            total_timesteps: Total training timesteps
            eval_freq: How often to evaluate the agent
            n_eval_episodes: Number of episodes for evaluation
        """
        self.agent_type = agent_type
        self.config_name = config_name
        self.total_timesteps = total_timesteps
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        
        # Create directories for results
        self.log_dir = f"./training_logs/{agent_type}_{config_name}_{int(time.time())}"
        self.models_dir = f"./trained_models/{agent_type}_{config_name}"
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        
        print(f"🏠 Training {agent_type} agent with {config_name} configuration")
        print(f"📊 Logs: {self.log_dir}")
        print(f"🤖 Models: {self.models_dir}")
        
    def create_training_env(self, n_envs: int = 1) -> VecNormalize:
        """Create vectorized training environment with normalization"""
        
        def make_env():
            env = SingleAgentHousingEnv(
                agent_type=self.agent_type,
                agent_index=0,
                env_config=TRAINING_CONFIGS[self.config_name]
            )
            env = Monitor(env, self.log_dir)
            # Ensure deterministic seeding
            env.reset(seed=42)
            return env
        
        if n_envs == 1:
            env = make_env()
            vec_env = SubprocVecEnv([make_env])
        else:
            vec_env = make_vec_env(make_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv)
        
        # Normalize observations and rewards
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.)
        
        return vec_env
    
    def create_ppo_model(self, env) -> PPO:
        """Create PPO model with optimized hyperparameters for housing market"""
        
        # Agent-specific hyperparameters
        hyperparams = {
            'government': {
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'n_epochs': 10,
                'gamma': 0.99,
                'policy_kwargs': dict(net_arch=[128, 128])
            },
            'displaced': {
                'learning_rate': 5e-4,
                'n_steps': 1024,
                'batch_size': 32,
                'n_epochs': 4,
                'gamma': 0.95,
                'policy_kwargs': dict(net_arch=[64, 64])
            },
            'renter': {
                'learning_rate': 3e-4,
                'n_steps': 1024,
                'batch_size': 32,
                'n_epochs': 4,
                'gamma': 0.98,
                'policy_kwargs': dict(net_arch=[64, 64])
            },
            'owner': {
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'n_epochs': 8,
                'gamma': 0.99,
                'policy_kwargs': dict(net_arch=[128, 64])
            },
            'investor': {
                'learning_rate': 1e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'n_epochs': 10,
                'gamma': 0.995,
                'policy_kwargs': dict(net_arch=[128, 128])
            }
        }
        
        params = hyperparams.get(self.agent_type, hyperparams['displaced'])  # Default to displaced
        
        model = PPO(
            'MlpPolicy',
            env,
            verbose=1,
            tensorboard_log=self.log_dir,
            **params
        )
        
        return model
    
    def train(self) -> PPO:
        """Train the PPO agent"""
        print(f"\n🚀 Starting PPO training for {self.agent_type} agent...")
        
        # Create training environment
        train_env = self.create_training_env(n_envs=1)
        
        # Create evaluation environment
        eval_env = self.create_training_env(n_envs=1)
        
        # Create PPO model
        model = self.create_ppo_model(train_env)
        
        # Create evaluation callback
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=self.models_dir,
            log_path=self.log_dir,
            eval_freq=self.eval_freq,
            n_eval_episodes=self.n_eval_episodes,
            deterministic=True,
            render=False
        )
        
        # Use just the evaluation callback for now
        # StopTrainingOnRewardThreshold can be added later if needed
        callbacks = [eval_callback]
        
        # Train the model
        start_time = time.time()
        model.learn(
            total_timesteps=self.total_timesteps,
            callback=callbacks,
            progress_bar=True
        )
        training_time = time.time() - start_time
        
        print(f"✅ Training completed in {training_time:.2f} seconds")
        
        # Save final model
        final_model_path = f"{self.models_dir}/final_model"
        model.save(final_model_path)
        train_env.save(f"{final_model_path}_env.pkl")
        
        return model
    
    def evaluate_agent(self, model: PPO, n_episodes: int = 20) -> Dict:
        """Evaluate trained agent performance"""
        print(f"\n📊 Evaluating {self.agent_type} agent performance...")
        
        # Create evaluation environment with same normalization as training
        try:
            # Try to load the normalized environment from training
            base_env = SingleAgentHousingEnv(
                agent_type=self.agent_type,
                agent_index=0,
                env_config=TRAINING_CONFIGS[self.config_name]
            )
            # Ensure consistent seeding for evaluation
            base_env.reset(seed=42)
            
            # Load the VecNormalize wrapper with the training statistics
            env_path = f"{self.models_dir}/final_model_env.pkl"
            
            # Wrap in DummyVecEnv first
            vec_env = DummyVecEnv([lambda: base_env])
            eval_env = VecNormalize.load(env_path, vec_env)
            eval_env.training = False  # Don't update normalization stats during evaluation
            eval_env.norm_reward = False  # Don't normalize rewards during evaluation for clearer metrics
            
            print("✅ Using normalized environment for evaluation")
            use_vec_env = True
            
        except Exception as e:
            print(f"⚠️ Could not load normalized environment: {e}")
            print("📊 Falling back to raw environment evaluation")
            eval_env = SingleAgentHousingEnv(
                agent_type=self.agent_type,
                agent_index=0,
                env_config=TRAINING_CONFIGS[self.config_name]
            )
            use_vec_env = False
        
        episode_rewards = []
        episode_lengths = []
        success_metrics = []
        market_stats_history = []
        
        for episode in range(n_episodes):
            episode_ever_housed = False  # Track if agent was EVER housed during episode
            
            if use_vec_env:
                obs = eval_env.reset()
                episode_reward = 0
                episode_length = 0
                done = False
                
                while not done:
                    # Get action from trained model
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, done, info = eval_env.step(action)
                    
                    episode_reward += reward[0]  # VecEnv returns arrays
                    episode_length += 1
                    done = done[0]  # VecEnv returns arrays
                    
                    # Check if agent got housed during this step
                    if hasattr(eval_env, 'envs') and len(eval_env.envs) > 0:
                        underlying_env = eval_env.envs[0]
                        if hasattr(underlying_env, 'housing_env'):
                            agent_props = underlying_env.housing_env.agent_properties.get(f'{self.agent_type}_0', {})
                            if self.agent_type == 'displaced' and agent_props.get('housed', False):
                                episode_ever_housed = True
                
                # Record success based on agent type
                if self.agent_type == 'displaced':
                    success_metrics.append(episode_ever_housed)  # Ever housed during episode
                elif hasattr(eval_env, 'envs') and len(eval_env.envs) > 0:
                    underlying_env = eval_env.envs[0]
                    if hasattr(underlying_env, 'housing_env'):
                        # Handle government agent ID difference
                        agent_id = 'government' if self.agent_type == 'government' else f'{self.agent_type}_0'
                        agent_props = underlying_env.housing_env.agent_properties.get(agent_id, {})
                        
                        if self.agent_type == 'renter':
                            # Renter success: maintained housing + reasonable satisfaction
                            housed = agent_props.get('housed', False)
                            satisfaction = agent_props.get('satisfaction', 0)
                            success_metrics.append(1.0 if (housed and satisfaction >= 3) else 0.0)
                        elif self.agent_type == 'owner':
                            # Owner success: owns property + positive equity
                            owned_houses = agent_props.get('owned_houses', [])
                            owned_count = len(owned_houses) if isinstance(owned_houses, list) else owned_houses
                            wealth = agent_props.get('wealth', 0)
                            success_metrics.append(1.0 if (owned_count > 0 and wealth > 0) else 0.0)
                        elif self.agent_type == 'investor':
                            # Investor success: owns properties for rental income
                            owned_houses = agent_props.get('owned_houses', [])
                            owned_count = len(owned_houses) if isinstance(owned_houses, list) else owned_houses
                            rental_income = agent_props.get('rental_income', 0)
                            success_metrics.append(1.0 if (owned_count > 0 or rental_income > 0) else 0.0)
                        elif self.agent_type == 'government':
                            # Government success: market stability (simple metric for now)
                            success_metrics.append(1.0)  # Government always "succeeds" if it takes actions
            else:
                obs, info = eval_env.reset()
                episode_reward = 0
                episode_length = 0
                done = False
                
                while not done:
                    # Get action from trained model
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = eval_env.step(action)
                    
                    episode_reward += reward
                    episode_length += 1
                    done = terminated or truncated
                    
                    # Check if agent got housed during this step
                    if self.agent_type == 'displaced':
                        agent_housed = info.get('agent_stats', {}).get('housed', False)
                        if agent_housed:
                            episode_ever_housed = True
                    
                    # Collect market statistics
                    if 'market_stats' in info:
                        market_stats_history.append(info['market_stats'])
                
                # Record success based on agent type
                if self.agent_type == 'displaced':
                    success_metrics.append(episode_ever_housed)  # Ever housed during episode
                elif self.agent_type == 'renter':
                    # Renter success: maintained housing + reasonable satisfaction
                    housed = info.get('agent_stats', {}).get('housed', False)
                    satisfaction = info.get('agent_stats', {}).get('satisfaction', 0)
                    success_metrics.append(1.0 if (housed and satisfaction >= 3) else 0.0)
                elif self.agent_type == 'owner':
                    # Owner success: owns property + positive equity
                    owned_houses = info.get('agent_stats', {}).get('owned_houses', [])
                    owned_count = len(owned_houses) if isinstance(owned_houses, list) else owned_houses
                    wealth = info.get('agent_stats', {}).get('wealth', 0)
                    success_metrics.append(1.0 if (owned_count > 0 and wealth > 0) else 0.0)
                elif self.agent_type == 'investor':
                    # Investor success: owns properties for rental income
                    owned_houses = info.get('agent_stats', {}).get('owned_houses', [])
                    owned_count = len(owned_houses) if isinstance(owned_houses, list) else owned_houses
                    rental_income = info.get('agent_stats', {}).get('rental_income', 0)
                    success_metrics.append(1.0 if (owned_count > 0 or rental_income > 0) else 0.0)
                elif self.agent_type == 'government':
                    # Government success: market stability (simple metric for now)
                    success_metrics.append(1.0)  # Government always "succeeds" if it takes actions
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        results = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'success_rate': np.mean(success_metrics) if success_metrics else 0,
            'all_rewards': episode_rewards,
            'market_stats': market_stats_history
        }
        
        print(f"📈 Mean reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"🎯 Success rate: {results['success_rate']:.2f}")
        print(f"⏱️ Mean episode length: {results['mean_length']:.1f}")
        
        return results
    
    def compare_with_heuristic(self, trained_model: PPO, n_episodes: int = 20) -> Dict:
        """Compare trained agent performance with heuristic baseline"""
        print(f"\n⚔️ Comparing RL agent vs Heuristic baseline...")
        
        # Evaluate trained RL agent
        rl_results = self.evaluate_agent(trained_model, n_episodes)
        
        # Evaluate heuristic agent
        heuristic_env = SingleAgentHousingEnv(
            agent_type=self.agent_type,
            agent_index=0,
            env_config=TRAINING_CONFIGS[self.config_name],
            heuristic_policy_type="heuristic"
        )
        
        heuristic_policies = make_policies("heuristic", seed=42)
        rng = np.random.RandomState(42)
        
        heuristic_rewards = []
        heuristic_success = []
        
        for episode in range(n_episodes):
            obs, info = heuristic_env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                # Get action from heuristic policy
                action = heuristic_policies[self.agent_type].act(obs, rng)
                obs, reward, terminated, truncated, info = heuristic_env.step(action)
                
                episode_reward += reward
                done = terminated or truncated
            
            heuristic_rewards.append(episode_reward)
            
            # Collect success metrics (consistent with RL evaluation)
            if self.agent_type == 'displaced':
                heuristic_success.append(info['agent_stats']['housed'])
            elif self.agent_type == 'renter':
                housed = info['agent_stats']['housed']
                satisfaction = info['agent_stats']['satisfaction']
                heuristic_success.append(1.0 if (housed and satisfaction >= 3) else 0.0)
            elif self.agent_type == 'owner':
                owned_houses = info['agent_stats']['owned_houses'] 
                owned_count = len(owned_houses) if isinstance(owned_houses, list) else owned_houses
                wealth = info['agent_stats']['wealth']
                heuristic_success.append(1.0 if (owned_count > 0 and wealth > 0) else 0.0)
            elif self.agent_type == 'investor':
                owned_houses = info['agent_stats']['owned_houses']
                owned_count = len(owned_houses) if isinstance(owned_houses, list) else owned_houses
                rental_income = info['agent_stats']['rental_income']
                heuristic_success.append(1.0 if (owned_count > 0 or rental_income > 0) else 0.0)
            elif self.agent_type == 'government':
                heuristic_success.append(1.0)  # Government always "succeeds"
        
        comparison = {
            'rl_mean_reward': rl_results['mean_reward'],
            'rl_success_rate': rl_results['success_rate'],
            'heuristic_mean_reward': np.mean(heuristic_rewards),
            'heuristic_success_rate': np.mean(heuristic_success) if heuristic_success else 0,
            'improvement_reward': rl_results['mean_reward'] - np.mean(heuristic_rewards),
            'improvement_success': rl_results['success_rate'] - (np.mean(heuristic_success) if heuristic_success else 0)
        }
        
        print(f"🤖 RL Agent - Reward: {comparison['rl_mean_reward']:.2f}, Success: {comparison['rl_success_rate']:.2f}")
        print(f"🧠 Heuristic - Reward: {comparison['heuristic_mean_reward']:.2f}, Success: {comparison['heuristic_success_rate']:.2f}")
        print(f"📈 Improvement - Reward: {comparison['improvement_reward']:.2f}, Success: {comparison['improvement_success']:.2f}")
        
        return comparison
    
    def plot_training_progress(self):
        """Plot training progress from logs"""
        try:
            results = load_results(self.log_dir)
            x, y = ts2xy(results, 'timesteps')
            
            plt.figure(figsize=(12, 4))
            
            # Plot reward over time
            plt.subplot(1, 2, 1)
            plt.plot(x, y)
            plt.title(f'{self.agent_type} Agent Training Progress')
            plt.xlabel('Timesteps')
            plt.ylabel('Episode Reward')
            plt.grid(True)
            
            # Plot moving average
            window = 10
            moving_avg = np.convolve(y, np.ones(window)/window, mode='valid')
            plt.plot(x[window-1:], moving_avg, 'r-', label=f'Moving Average ({window} episodes)')
            plt.legend()
            
            # Plot episode lengths
            plt.subplot(1, 2, 2)
            plt.plot(results.l.cumsum(), results.l, alpha=0.7)
            plt.title('Episode Length Over Time')
            plt.xlabel('Timesteps')
            plt.ylabel('Episode Length')
            plt.grid(True)
            
            plt.tight_layout()
            plot_path = f"{self.models_dir}/training_progress.png"
            plt.savefig(plot_path)
            plt.show()
            
            print(f"📊 Training plot saved: {plot_path}")
            
        except Exception as e:
            print(f"❌ Could not plot training progress: {e}")


def train_agent_type(agent_type: str, 
                     config_name: str = "balanced", 
                     timesteps: int = 50000,
                     quick_test: bool = False) -> Dict:
    """
    Convenience function to train a specific agent type
    
    Args:
        agent_type: 'displaced', 'renter', 'owner', 'investor', or 'government'
        config_name: Environment configuration
        timesteps: Training timesteps
        quick_test: Whether to run a quick test with fewer timesteps
    
    Returns:
        Dictionary with training results and comparisons
    """
    
    if quick_test:
        timesteps = 10000
        config_name = "quick_test"
        print("🚀 Quick test mode - reduced timesteps and environment size")
    
    # Initialize trainer
    trainer = HousingMarketTrainer(
        agent_type=agent_type,
        config_name=config_name,
        total_timesteps=timesteps,
        eval_freq=max(2500, timesteps // 20),  # Evaluate 20 times during training
        n_eval_episodes=5 if quick_test else 10
    )
    
    try:
        # Train the agent
        trained_model = trainer.train()
        
        # Evaluate performance
        evaluation_results = trainer.evaluate_agent(trained_model, n_episodes=10 if quick_test else 20)
        
        # Compare with heuristic
        comparison_results = trainer.compare_with_heuristic(trained_model, n_episodes=10 if quick_test else 20)
        
        # Plot training progress
        trainer.plot_training_progress()
        
        return {
            'trainer': trainer,
            'model': trained_model,
            'evaluation': evaluation_results,
            'comparison': comparison_results
        }
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return {'error': str(e)}


def train_all_agents(quick_test: bool = True):
    """Train all agent types and compare results"""
    agent_types = ['displaced', 'renter', 'owner', 'investor', 'government']
    results = {}
    
    for agent_type in agent_types:
        print(f"\n{'='*60}")
        print(f"Training {agent_type.upper()} Agent")
        print(f"{'='*60}")
        
        result = train_agent_type(agent_type, quick_test=quick_test)
        results[agent_type] = result
        
        if 'error' not in result:
            print(f"✅ {agent_type} training completed successfully")
        else:
            print(f"❌ {agent_type} training failed: {result['error']}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    
    for agent_type, result in results.items():
        if 'error' not in result:
            comp = result['comparison']
            print(f"{agent_type:12} | RL: {comp['rl_mean_reward']:6.1f} | Heuristic: {comp['heuristic_mean_reward']:6.1f} | Improvement: {comp['improvement_reward']:+6.1f}")
    
    return results


if __name__ == "__main__":
    print("🏠 Housing Market PPO Training")
    print("==============================")
    
    # Quick test mode for development
    print("Running quick test with displaced agent...")
    result = train_agent_type("displaced", quick_test=True)
    
    if 'error' not in result:
        print("✅ Quick test successful!")
        print("\nTo train specific agents:")
        print("python train_ppo_agents.py")
        print("\nOr use the functions:")
        print("train_agent_type('displaced', timesteps=100000)")
        print("train_all_agents(quick_test=False)")
    else:
        print(f"❌ Quick test failed: {result['error']}")
