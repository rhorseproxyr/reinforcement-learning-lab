import torch.nn as nn
from config import HIDDEN_SIZE


class PolicyNetwork(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, action_dim)
        )

    def forward(self, state):
        return self.network(state)


class ValueNetwork(nn.Module):

    def __init__(self, state_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, 1)
        )

    def forward(self, state):
        return self.network(state).squeeze(-1)
