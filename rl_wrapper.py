import gymnasium as gym
import numpy as np
from typing import Dict, Any, Optional, Tuple
from problemA_starter_code import MultiAgentHousingEnv
from policies import make_policies


class SingleAgentHousingEnv(gym.Env):
    """
    Gymnasium wrapper for training individual agent types in the housing market.

    This wrapper allows us to:
    1. Train one agent type at a time (e.g., displaced agents)
    2. Use heuristic policies for all other agents
    3. Work with standard single-agent RL algorithms
    """
    
    def __init__(self, 
                 agent_type: str,
                 agent_index: int = 0,
                 env_config: Dict = None,
                 heuristic_policy_type: str = "heuristic"):
        """
        Args:
            agent_type: Type of agent to train ('displaced', 'renter', 'owner', 'investor', 'government')
            agent_index: Which specific agent of this type to train (0 = first agent)
            env_config: Configuration for the underlying housing environment
            heuristic_policy_type: Policy type for non-training agents
        """
        super().__init__()
        
        self.agent_type = agent_type
        self.agent_index = agent_index
        self.heuristic_policy_type = heuristic_policy_type
        
        # Default environment configuration
        default_config = {
            'num_displaced': 20,
            'num_renters': 30,
            'num_owners': 25,
            'num_investors': 10,
            'num_houses': 80,
            'max_steps': 100
        }
        self.env_config = {**default_config, **(env_config or {})}
        
        # Create the underlying multi-agent environment
        self.housing_env = MultiAgentHousingEnv(**self.env_config)
        
        # Initialize heuristic policies for other agents
        self.heuristic_policies = make_policies(heuristic_policy_type, seed=42)
        self.rng = np.random.RandomState(42)
        
        # Determine our training agent ID
        if agent_type == "government":
            self.training_agent_id = "government"
        else:
            self.training_agent_id = f"{agent_type}_{agent_index}"
        
        # Define action and observation spaces based on agent type
        self._setup_spaces()
        
        # Reset environment
        self.reset()
    
    def _setup_spaces(self):
        """Setup action and observation spaces for the training agent"""
        # Get action space for our agent type
        self.action_space = self.housing_env.action_spaces[self.training_agent_id]
        
        # Get observation space for our agent type  
        self.observation_space = self.housing_env.observation_spaces[self.training_agent_id]
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset environment and return initial observation"""
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        else:
            seed = 42  # Default deterministic seed
            self.rng = np.random.RandomState(seed)
        
        # Reset the underlying environment with consistent seed
        observations, infos = self.housing_env.reset(seed=seed, options=options)
        
        # Extract our agent's observation
        our_observation = observations[self.training_agent_id]
        our_info = infos[self.training_agent_id]
        
        return our_observation, our_info
    
    def step(self, action: int):
        """Take a step with the given action for our training agent"""
        # Collect actions from all agents
        actions = {}
        
        # Get our training agent's action (from RL agent)
        actions[self.training_agent_id] = action
        
        # Get actions from all other agents using heuristic policies
        observations = self.housing_env._get_observations()
        
        for agent_id in self.housing_env.agents:
            if agent_id != self.training_agent_id:
                # Determine agent group for heuristic policy
                if agent_id == "government":
                    agent_group = "government"
                else:
                    agent_group = agent_id.split("_")[0]
                
                # Get action from heuristic policy
                agent_obs = observations[agent_id]
                heuristic_action = self.heuristic_policies[agent_group].act(agent_obs, self.rng)
                actions[agent_id] = heuristic_action
        
        # Execute step in the underlying environment
        step_observations, rewards, terminated, truncated, infos = self.housing_env.step(actions)
        
        # Extract results for our training agent
        our_observation = step_observations[self.training_agent_id]
        our_reward = rewards[self.training_agent_id]
        our_terminated = terminated[self.training_agent_id]
        our_truncated = truncated[self.training_agent_id]
        our_info = infos[self.training_agent_id]
        
        # Add additional info for training
        our_info.update({
            'market_stats': self._get_market_stats(),
            'agent_stats': self._get_agent_stats(),
            'episode_step': self.housing_env.current_step
        })
        
        return our_observation, our_reward, our_terminated, our_truncated, our_info
    
    def _get_market_stats(self) -> Dict:
        """Get current market statistics for analysis"""
        return {
            'avg_price': np.mean([h.price for h in self.housing_env.housing_stock]),
            'avg_rent': np.mean([h.rent for h in self.housing_env.housing_stock]),
            'vacancy_rate': sum(1 for h in self.housing_env.housing_stock if h.status == "vacant") / len(self.housing_env.housing_stock),
            'displaced_count': len([a for a in self.housing_env.agents if "displaced" in a and not self.housing_env.agent_properties[a]["housed"]]),
            'total_houses': len(self.housing_env.housing_stock)
        }
    
    def _get_agent_stats(self) -> Dict:
        """Get statistics for our training agent"""
        agent_props = self.housing_env.agent_properties[self.training_agent_id]
        
        stats = {
            'wealth': agent_props.get('wealth', 0),
            'income': agent_props.get('income', 0),
            'housed': agent_props.get('housed', False),
            'satisfaction': agent_props.get('satisfaction', 0)
        }
        
        # Add type-specific stats
        if self.agent_type in ['owner', 'investor']:
            stats['owned_houses'] = len(agent_props.get('owned_houses', []))
            stats['rental_income'] = agent_props.get('rental_income', 0)
        
        if self.agent_type == 'government':
            stats['budget'] = agent_props.get('budget', 0)
        
        return stats
    
    def render(self, mode='human'):
        """Render the environment (delegate to underlying environment)"""
        return self.housing_env.render()
    
    def close(self):
        """Close the environment"""
        pass


class MultiAgentTrainingEnv:
    """
    Helper class for training multiple agent types simultaneously
    """
    
    def __init__(self, env_config: Dict = None):
        self.env_config = env_config or {}
        self.trained_agents = {}
        
    def create_training_env(self, agent_type: str, agent_index: int = 0) -> SingleAgentHousingEnv:
        """Create a training environment for a specific agent"""
        return SingleAgentHousingEnv(
            agent_type=agent_type,
            agent_index=agent_index,
            env_config=self.env_config
        )
    
    def register_trained_agent(self, agent_type: str, model):
        """Register a trained model for an agent type"""
        self.trained_agents[agent_type] = model
    
    def create_mixed_env(self, training_agent_type: str, training_agent_index: int = 0):
        """
        Create environment where some agents use trained models and one is being trained
        """
        # This would be used for advanced training where multiple agent types
        # have learned policies competing against each other
        pass


def make_training_env(agent_type: str, agent_index: int = 0, **env_kwargs):
    """
    Convenience function to create training environments
    
    Args:
        agent_type: 'displaced', 'renter', 'owner', 'investor', or 'government'
        agent_index: Which agent of this type to train
        **env_kwargs: Additional environment configuration
    
    Returns:
        SingleAgentHousingEnv ready for RL training
    """
    return SingleAgentHousingEnv(
        agent_type=agent_type,
        agent_index=agent_index,
        env_config=env_kwargs
    )


# Predefined environment configurations for different training scenarios
TRAINING_CONFIGS = {
    "quick_test": {
        'num_displaced': 10,
        'num_renters': 15,
        'num_owners': 10,
        'num_investors': 5,
        'num_houses': 35,
        'max_steps': 50
    },
    
    "balanced": {
        'num_displaced': 20,
        'num_renters': 30,
        'num_owners': 25,
        'num_investors': 10,
        'num_houses': 80,
        'max_steps': 100
    },
    
    "housing_crisis": {
        'num_displaced': 40,
        'num_renters': 20,
        'num_owners': 15,
        'num_investors': 15,
        'num_houses': 60,
        'max_steps': 100
    },
    
    "investor_heavy": {
        'num_displaced': 15,
        'num_renters': 20,
        'num_owners': 15,
        'num_investors': 25,
        'num_houses': 70,
        'max_steps': 100
    }
}
