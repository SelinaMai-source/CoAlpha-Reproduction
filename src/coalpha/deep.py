"""Fixed CPU comparison models for alternate-data diagnostics."""
import numpy as np

from .state import Blocked

DEEP_MODELS = ("CNN", "GRU", "LSTM", "Transformer")
WINDOW = 10


class DeepRegressor:
    def __init__(self, method):
        self.method = method

    def fit(self, x, y):
        try:
            import torch
            from torch import nn
        except ImportError:
            raise Blocked("BLOCKED_COMPARATOR", "The isolated CPU PyTorch environment is unavailable") from None
        torch.manual_seed(34)
        torch.set_num_threads(2)
        n_input, hidden = x.shape[1] // WINDOW, 12
        method = self.method

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.output = nn.Linear(hidden, 1)
                if method == "CNN":
                    self.convolution = nn.Conv1d(n_input, hidden, kernel_size=3, padding=1)
                elif method in ("GRU", "LSTM"):
                    self.recurrent = (nn.GRU if method == "GRU" else nn.LSTM)(n_input, hidden, batch_first=True)
                else:
                    self.project = nn.Linear(n_input, hidden)
                    self.position = nn.Parameter(torch.zeros(1, WINDOW, hidden))
                    self.attention = nn.TransformerEncoderLayer(d_model=hidden, nhead=3, dim_feedforward=24,
                                                                batch_first=True, dropout=0)

            def forward(self, features):
                if method == "CNN":
                    value = self.convolution(features.transpose(1, 2)).relu().mean(dim=2)
                elif method in ("GRU", "LSTM"):
                    value = self.recurrent(features)[0][:, -1]
                else:
                    value = self.attention(self.project(features) + self.position)[:, -1]
                return self.output(value).squeeze(-1)

        self.net = Network()
        self.torch = torch
        self.dim = n_input
        params = torch.optim.Adam(self.net.parameters(), lr=.001)
        loss = nn.HuberLoss(delta=.1)
        study = self._matrix(x)
        target = torch.as_tensor(np.asarray(y, dtype=np.float32))
        for _ in range(3):
            self.net.train()
            for batch in torch.randperm(len(study)).split(4096):
                params.zero_grad(set_to_none=True)
                loss(self.net(study[batch]), target[batch]).backward()
                params.step()
        return self

    def _matrix(self, data):
        return self.torch.as_tensor(np.asarray(data, dtype=np.float32)).clamp(-12, 12).reshape(-1, WINDOW, self.dim)

    def predict(self, x):
        self.net.eval()
        with self.torch.inference_mode():
            chunks = self._matrix(x).split(4096)
            return self.torch.cat([self.net(block) for block in chunks]).numpy()
