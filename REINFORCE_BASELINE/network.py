import torch.nn as nn


class ActorNetwork(nn.Module):
    def __init__(self, input_size, hidden, output):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output)
        )

    def forward(self, state):
        return self.network(state)


class CriticNetwork(nn.Module):
    def __init__(self, input_size, hidden):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, state):
        return self.network(state)
