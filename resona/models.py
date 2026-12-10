"""Stage 3: the five classifiers. All take (B, 1, 64, 128) normalised log-mels, return 6 logits.

  mlp          per-band mean+std over time -> small MLP (no time information at all)
  cnn          4 conv blocks + global average pooling (Grad-CAM uses .last_conv)
  crnn_lstm    CNN front end -> BiLSTM -> additive attention pooling
  crnn_gru     same with a BiGRU
  transformer  each time frame is a token -> 3 encoder layers -> mean pooling
"""
import torch
import torch.nn as nn

from . import config as C

MODEL_NAMES = ("mlp", "cnn", "crnn_lstm", "crnn_gru", "transformer")


class MLP(nn.Module):
    def __init__(self, n_classes=C.N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * C.N_MELS, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes))

    def forward(self, x):
        x = x.squeeze(1)                                       # (B, 64, 128)
        stats = torch.cat([x.mean(dim=2), x.std(dim=2)], dim=1)  # (B, 128): summary over time
        return self.net(stats)


def conv_block(c_in, c_out, pool):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                         nn.MaxPool2d(pool))


class CNN(nn.Module):
    def __init__(self, n_classes=C.N_CLASSES):
        super().__init__()
        chans = [1, 32, 64, 128, 128]
        self.features = nn.Sequential(*[conv_block(chans[i], chans[i + 1], 2) for i in range(4)])
        self.last_conv = self.features[-1][0]  # Grad-CAM hooks this layer
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        x = self.features(x)               # (B, 128, 4, 8)
        return self.head(x.mean(dim=(2, 3)))  # global average pooling


class AttentionPool(nn.Module):
    """Additive attention: score_t = v . tanh(W h_t); output = sum_t softmax(score)_t * h_t."""

    def __init__(self, dim, att_dim=128):
        super().__init__()
        self.proj = nn.Linear(dim, att_dim)
        self.v = nn.Linear(att_dim, 1, bias=False)
        self.last_weights = None  # (B, T) kept for the attention figure

    def forward(self, h):                  # h: (B, T, dim)
        w = torch.softmax(self.v(torch.tanh(self.proj(h))).squeeze(-1), dim=1)
        self.last_weights = w.detach()
        return (w.unsqueeze(-1) * h).sum(dim=1)


class CRNN(nn.Module):
    def __init__(self, rnn_type="lstm", n_classes=C.N_CLASSES, hidden=128):
        super().__init__()
        # Pool only along frequency (2,1) so all 128 time steps reach the RNN.
        self.features = nn.Sequential(conv_block(1, 32, (2, 1)), conv_block(32, 64, (2, 1)),
                                      conv_block(64, 64, (2, 1)))  # -> (B, 64, 8, 128)
        rnn = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn(64 * 8, hidden, batch_first=True, bidirectional=True)
        self.attention = AttentionPool(2 * hidden)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        x = self.features(x)
        B, ch, f, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, ch * f)  # one feature vector per time frame
        h, _ = self.rnn(x)
        return self.head(self.attention(h))


class TransformerClassifier(nn.Module):
    def __init__(self, n_classes=C.N_CLASSES, d_model=128):
        super().__init__()
        self.proj = nn.Linear(C.N_MELS, d_model)
        self.pos = nn.Parameter(torch.zeros(1, C.N_FRAMES, d_model))  # learned positions
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=256, dropout=0.1,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=3, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        tokens = self.proj(x.squeeze(1).transpose(1, 2)) + self.pos  # (B, 128 frames, d_model)
        return self.head(self.encoder(tokens).mean(dim=1))


def build_model(name):
    return {"mlp": MLP, "cnn": CNN, "crnn_lstm": lambda: CRNN("lstm"),
            "crnn_gru": lambda: CRNN("gru"), "transformer": TransformerClassifier}[name]()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for n in MODEL_NAMES:
        print(f"{n:12s} {count_params(build_model(n)):>9,d} parameters")
