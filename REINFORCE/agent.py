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
