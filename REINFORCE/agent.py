class ReinforceAgent:

    def __init__(self, gamma, lr, n_obs, n_hidden, n_actions):

        self.gamma = gamma

        self.policy = Network(n_obs, n_hidden, n_actions)

        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=lr
        )

        self.log_probs = []
        self.rewards = []

    def select_action(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32)
    
        logits = self.policy(state_tensor)
    
        dist = Categorical(logits=logits)
    
        action = dist.sample()
    
        self.log_probs.append(dist.log_prob(action))
    
        return action.item()

    def store_reward(self, reward):
    self.rewards.append(reward)

    def compute_returns(self):
    
        G = 0
        returns = []
    
        for reward in reversed(self.rewards):
            G = reward + self.gamma * G
            returns.insert(0, G)
    
        return torch.tensor(returns, dtype=torch.float32)
