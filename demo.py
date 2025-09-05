"""
Demo script for Multi-Agent RL Housing Market Simulation
Quick demonstration of trained agents in action
"""

from train_ppo_agents import HousingMarketTrainer
from stable_baselines3 import PPO
import os

def run_demo():
    """Run a quick demo of the trained RL agents"""
    print("🏠 MULTI-AGENT RL HOUSING MARKET DEMO")
    print("=" * 50)
    print("Demonstrating trained RL agents vs heuristic baselines")
    print("")
    
    agent_types = ["displaced", "renter", "owner", "investor", "government"]
    
    for i, agent_type in enumerate(agent_types, 1):
        print(f"[{i}/5] 🤖 Testing {agent_type.upper()} agent...")
        
        try:
            # Create trainer
            trainer = HousingMarketTrainer(
                agent_type=agent_type,
                config_name="balanced",
                total_timesteps=10000  # Not used for demo
            )
            
            # Check if trained model exists
            model_path = f"{trainer.models_dir}/best_model.zip"
            
            if os.path.exists(model_path):
                # Load and evaluate
                model = PPO.load(model_path)
                
                # Quick evaluation (3 episodes)
                results = trainer.evaluate_agent(model, n_episodes=3)
                comparison = trainer.compare_with_heuristic(model, n_episodes=3)
                
                # Display results
                improvement = comparison['improvement_reward']
                improvement_pct = (improvement / abs(comparison['heuristic_mean_reward']) * 100) if comparison['heuristic_mean_reward'] != 0 else 0
                
                status = "🚀 SUPERIOR" if improvement > 500 else "✅ BETTER" if improvement > 0 else "⚖️ COMPETITIVE"
                
                print(f"   {status}: RL={comparison['rl_mean_reward']:.0f} vs Heuristic={comparison['heuristic_mean_reward']:.0f}")
                print(f"   Success Rate: {comparison['rl_success_rate']:.0%} | Improvement: {improvement_pct:+.1f}%")
                
            else:
                print(f"   ⚠️ No trained model found - run training first")
                print(f"   Missing: {model_path}")
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        print("")
    
    print("🎯 DEMO COMPLETE!")
    print("\nTo train agents from scratch, run:")
    print("   python train_all_agents.py")
    print("\nFor comprehensive analysis, run:")  
    print("   python final_assignment_completion.py")

if __name__ == "__main__":
    run_demo()
