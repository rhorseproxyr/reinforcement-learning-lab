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
