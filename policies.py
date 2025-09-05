import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Dict


class BasePolicy(ABC):
    """Abstract base class for all policies"""
    
    def __init__(self, seed: int = None):
        self.rng = np.random.RandomState(seed)
    
    @abstractmethod
    def act(self, observation: np.ndarray, rng: np.random.RandomState) -> int:
        """Return action given observation"""
        pass


class GovernmentHeuristicPolicy(BasePolicy):
    """Heuristic policy for government agent focused on market stability"""
    
    def __init__(self, seed: int = None):
        super().__init__(seed)
        self.last_displaced_ratio = 0.0
        self.last_affordability_ratio = 4.0
        self.construction_cooldown = 0
        
    def act(self, observation: np.ndarray, rng: np.random.RandomState) -> int:
        """
        Government observation indices:
        0: progress (step/max_steps), 1: interest_rate, 2: rent_control_active,
        3: avg_house_price/100k, 4: avg_rent/1k, 5: vacant_ratio, 6: rental_ratio,
        7: displaced_ratio, 8: housing_stock/100, 9: total_wealth/1M, 10: total_income/100k,
        11: investor_ownership_ratio, 12: avg_satisfaction, 13: investor_rental_income/10k,
        14: gov_budget/100k
        """
        
        displaced_ratio = observation[7]
        vacant_ratio = observation[5]
        avg_price = observation[3] * 100000  # Convert back to actual price
        avg_income = observation[10] * 10000  # Convert back to actual income
        affordability_ratio = avg_price / max(avg_income, 1)
        rent_control_active = observation[2]
        interest_rate = observation[1]
        gov_budget = observation[14] * 100000
        
        # Decrease construction cooldown
        if self.construction_cooldown > 0:
            self.construction_cooldown -= 1
        
        # Priority 1: Address high displacement (build houses)
        if displaced_ratio > 0.15 and gov_budget > 300000 and self.construction_cooldown == 0:
            self.construction_cooldown = 5  # Wait 5 steps before building again
            return 3  # Build houses
        
        # Priority 2: Market is overheated (high prices, low affordability)
        if affordability_ratio > 6.0 and interest_rate < 0.08:
            return 2  # Raise interest rate
        
        # Priority 3: Market is too cold (very low prices, high vacancy)
        if affordability_ratio < 2.5 and vacant_ratio > 0.3 and interest_rate > 0.03:
            return 1  # Lower interest rate
        
        # Priority 4: High rent burden but no rent control
        if displaced_ratio > 0.1 and not rent_control_active:
            return 4  # Rent control on
        
        # Priority 5: Low displacement and rent control is hurting supply
        if displaced_ratio < 0.05 and rent_control_active and vacant_ratio < 0.05:
            return 5  # Rent control off
        
        # Default: do nothing
        return 0


class DisplacedHeuristicPolicy(BasePolicy):
    """Heuristic policy for displaced agents focused on finding housing"""
    
    def act(self, observation: np.ndarray, rng: np.random.RandomState) -> int:
        """
        Displaced observation indices:
        0: wealth/100k, 1: income/10k, 2: housed, 3: affordable_houses_ratio,
        4: affordable_rentals_ratio, 5: avg_house_price/100k, 6: avg_rent/1k,
        7: satisfaction/10, 8: interest_rate, 9: rent_control_active
        """
        
        wealth = observation[0] * 100000
        income = observation[1] * 10000
        housed = observation[2]
        affordable_houses_ratio = observation[3]
        affordable_rentals_ratio = observation[4]
        
        # If already housed, do nothing
        if housed:
            return 0
        
        # Try to buy if we have decent wealth and there are affordable houses
        if wealth > 50000 and affordable_houses_ratio > 0.01:
            if rng.random() < 0.7:  # 70% chance to try buying first
                return 1  # Try to buy cheapest
        
        # Try to rent if there are affordable rentals
        if affordable_rentals_ratio > 0.01:
            return 2  # Try to rent cheapest
        
        # If income is high enough, try to rent even if ratios are low
        if income > 3000:  # Can afford ~$1000/month rent
            return 2  # Try to rent cheapest
        
        # Try to buy as last resort if we have any wealth
        if wealth > 20000:
            return 1  # Try to buy cheapest
        
        # Default: do nothing and hope market improves
        return 0


class RenterHeuristicPolicy(BasePolicy):
    """Heuristic policy for renters focused on housing satisfaction and costs"""
    
    def __init__(self, seed: int = None):
        super().__init__(seed)
        self.move_cooldown = 0
        
    def act(self, observation: np.ndarray, rng: np.random.RandomState) -> int:
        """
        Renter observation indices:
        0: wealth/100k, 1: income/10k, 2: housed, 3: current_rent/1k,
        4: satisfaction/10, 5: affordable_houses_ratio, 6: affordable_rentals_ratio,
        7: avg_house_price/100k, 8: avg_rent/1k, 9: interest_rate
        """
        
        wealth = observation[0] * 100000
        income = observation[1] * 10000
        current_rent = observation[3] * 1000
        satisfaction = observation[4]
        affordable_houses_ratio = observation[5]
        affordable_rentals_ratio = observation[6]
        
        # Decrease move cooldown
        if self.move_cooldown > 0:
            self.move_cooldown -= 1
        
        # Calculate rent burden
        rent_burden = current_rent / max(income, 1) if income > 0 else 1.0
        
        # Try to buy if we have significant wealth and low satisfaction with renting
        if (wealth > 100000 and 
            affordable_houses_ratio > 0.01 and 
            (satisfaction < 6 or rent_burden > 0.4)):
            return 3  # Try to buy
        
        # Move to cheaper place if rent burden is too high and there are alternatives
        if (rent_burden > 0.45 and 
            affordable_rentals_ratio > 0.01 and 
            self.move_cooldown == 0):
            self.move_cooldown = 3  # Wait before moving again
            return 1  # Move to cheaper
        
        # Move to better place if we have low satisfaction and can afford it
        if (satisfaction < 4 and 
            rent_burden < 0.25 and 
            self.move_cooldown == 0):
            self.move_cooldown = 3
            return 2  # Move to better (this would be a new action we'd need to add)
        
        # Default: stay put
        return 0


class OwnerHeuristicPolicy(BasePolicy):
    """Heuristic policy for owners focused on equity growth and property management"""
    
    def __init__(self, seed: int = None):
        super().__init__(seed)
        self.action_cooldown = 0
        
    def act(self, observation: np.ndarray, rng: np.random.RandomState) -> int:
        """
        Owner observation indices:
        0: wealth/100k, 1: income/10k, 2: equity/100k, 3: num_owned,
        4: housed, 5: avg_house_price/100k, 6: vacant_ratio,
        7: rental_ratio, 8: interest_rate, 9: rent_control_active
        """
        
        wealth = observation[0] * 100000
        income = observation[1] * 10000
        equity = observation[2] * 100000
        num_owned = observation[3]
        vacant_ratio = observation[6]
        rental_ratio = observation[7]
        interest_rate = observation[8]
        rent_control_active = observation[9]
        
        # Decrease action cooldown
        if self.action_cooldown > 0:
            self.action_cooldown -= 1
        
        # Rent out extra properties if rental market is tight and we have unused properties
        if (num_owned > 1 and 
            vacant_ratio < 0.15 and 
            not rent_control_active and
            self.action_cooldown == 0):
            self.action_cooldown = 2
            return 2  # Rent out house
        
        # Buy another property if we have wealth, good market conditions, and low interest rates
        if (wealth > 200000 and 
            interest_rate < 0.06 and 
            vacant_ratio > 0.05 and
            self.action_cooldown == 0):
            self.action_cooldown = 5  # Wait longer between purchases
            return 3  # Buy another
        
        # Sell property if market is overheated or we have too many properties
        if ((interest_rate > 0.08 or num_owned > 3) and 
            num_owned > 1 and
            self.action_cooldown == 0):
            self.action_cooldown = 3
            return 1  # Sell house
        
        # Default: do nothing
        return 0


class InvestorHeuristicPolicy(BasePolicy):
    """Heuristic policy for investors focused on ROI and market timing"""
    
    def __init__(self, seed: int = None):
        super().__init__(seed)
        self.action_cooldown = 0
        self.last_roi = 0.0
        
    def act(self, observation: np.ndarray, rng: np.random.RandomState) -> int:
        """
        Investor observation indices:
        0: wealth/100k, 1: income/10k, 2: rental_income/1k, 3: roi,
        4: num_owned, 5: avg_house_price/100k, 6: avg_rent/1k,
        7: vacant_ratio, 8: rental_ratio, 9: interest_rate
        """
        
        wealth = observation[0] * 100000
        rental_income = observation[2] * 1000
        roi = observation[3]
        num_owned = observation[4]
        vacant_ratio = observation[7]
        rental_ratio = observation[8]
        interest_rate = observation[9]
        
        # Decrease action cooldown
        if self.action_cooldown > 0:
            self.action_cooldown -= 1
        
        # Adjust rent if we have properties and market conditions warrant it
        if num_owned > 0 and self.action_cooldown == 0:
            # Raise rent if vacancy is low and we haven't adjusted recently
            if vacant_ratio < 0.1 and rental_ratio > 0.8:
                self.action_cooldown = 3
                return 3  # Adjust rent up
            # Lower rent if vacancy is high
            elif vacant_ratio > 0.25:
                self.action_cooldown = 3
                return 4  # Adjust rent down
        
        # Buy if we have capital, low interest rates, and good market conditions
        if (wealth > 200000 and 
            interest_rate < 0.07 and 
            vacant_ratio > 0.05 and
            (num_owned == 0 or roi > 3.0) and  # Good ROI or first investment
            self.action_cooldown == 0):
            self.action_cooldown = 5
            return 1  # Buy house
        
        # Sell if ROI is poor or market conditions are bad
        if (num_owned > 0 and 
            (roi < 1.5 or interest_rate > 0.09) and
            self.action_cooldown == 0):
            self.action_cooldown = 4
            return 2  # Sell house
        
        # Default: do nothing
        return 0


def make_policies(policy_type: str, seed: int = None) -> Dict[str, BasePolicy]:
    """
    Factory function to create policies for each agent type
    
    Args:
        policy_type: Type of policies to create ("heuristic", "random", etc.)
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary mapping agent group names to policy instances
    """
    
    if policy_type == "heuristic":
        return {
            "government": GovernmentHeuristicPolicy(seed),
            "displaced": DisplacedHeuristicPolicy(seed),
            "renter": RenterHeuristicPolicy(seed),
            "owner": OwnerHeuristicPolicy(seed),
            "investor": InvestorHeuristicPolicy(seed)
        }
    elif policy_type == "random":
        # Simple random policies for testing
        return {
            "government": RandomPolicy(6, seed),  # 6 possible actions
            "displaced": RandomPolicy(5, seed),   # 5 possible actions (updated for bidding)
            "renter": RandomPolicy(4, seed),      # 4 possible actions
            "owner": RandomPolicy(4, seed),       # 4 possible actions
            "investor": RandomPolicy(5, seed)     # 5 possible actions
        }
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")


class RandomPolicy(BasePolicy):
    """Random policy for baseline comparison"""
    
    def __init__(self, num_actions: int, seed: int = None):
        super().__init__(seed)
        self.num_actions = num_actions
    
    def act(self, observation: np.ndarray, rng: np.random.RandomState) -> int:
        return rng.randint(0, self.num_actions)
