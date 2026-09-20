import numpy as np

# Purpose: Simulate inventory management dynamics for RL training.
# Reward: Minimizes (Holding Cost + Stockout Cost + Ordering Cost).

class InventoryEnv:
    def __init__(self, data, config):
        self.data = data.reset_index(drop=True)
        self.max_steps = len(self.data) - 1
        self.current_step = 0
        
        self.current_inventory = config.get('initial_inventory', 50)
        self.lead_time = config.get('lead_time', 1)
        self.holding_cost = config.get('holding_cost', 0.5)
        self.stockout_cost = config.get('stockout_cost', 5.0)
        self.ordering_cost = config.get('ordering_cost', 10.0)
        
        self.action_space = [0, 10, 20, 50, 100]
        self.n_states = 7 # [Inv, Forecast, LeadTime, HoldCost, StockoutCost, Category, Sales]
        self.in_transit = [0] * self.lead_time

    def reset(self):
        self.current_step = 0
        self.current_inventory = 50
        self.in_transit = [0] * self.lead_time
        return self._get_state()

    def _get_state(self):
        row = self.data.iloc[self.current_step]
        return np.array([
            self.current_inventory,
            row['Forecasted_Demand'],
            self.lead_time,
            self.holding_cost,
            self.stockout_cost,
            row['Category'],
            row['Historical_Sales']
        ], dtype=np.float32)

    def step(self, action_idx):
        order_qty = self.action_space[action_idx]
        self.in_transit.append(order_qty)
        arrived = self.in_transit.pop(0)
        self.current_inventory += arrived
        
        realized_demand = self.data.iloc[self.current_step]['Actual_Demand']
        sales = min(self.current_inventory, realized_demand)
        missed = realized_demand - sales
        self.current_inventory -= sales
        
        reward = -(self.current_inventory * self.holding_cost + 
                   missed * self.stockout_cost + 
                   (self.ordering_cost if order_qty > 0 else 0))
        
        self.current_step += 1
        done = self.current_step >= self.max_steps
        next_state = self._get_state() if not done else np.zeros(self.n_states)
        
        return next_state, reward, done, {'inventory': self.current_inventory}
