import torch
import torch.nn as nn

class Predictor(nn.Module):
    def __init__(self, device, in_dim):
        super(Predictor, self).__init__()
        self.shared_layer = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        self.throughput_head = nn.Linear(64, 1)
        self.delay_head = nn.Linear(64, 1)
        self.loss_head = nn.Linear(64, 1)
        self.jitter_head = nn.Linear(64, 1)

    def forward(self, x):
        throughput = self.throughput_head(self.shared_layer(x))
        delay = self.delay_head(self.shared_layer(x))
        loss = self.loss_head(self.shared_layer(x))
        jitter = self.jitter_head(self.shared_layer(x))
        return throughput, delay, loss, jitter