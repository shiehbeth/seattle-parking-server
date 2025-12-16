# mlp.py
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, num_numerical, cat_cardinalities, embed_dim=8):
        super(MLP, self).__init__()

        # Create embedding layers for each categorical feature
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, embed_dim)
            for cardinality in cat_cardinalities
        ])

        # Final input = numerical + all embeddings
        mlp_input_dim = num_numerical + embed_dim * len(cat_cardinalities)

        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.LeakyReLU(),

            nn.Linear(32, 16),
            nn.LeakyReLU(),

            nn.Linear(16, 1)
        )

    def forward(self, x_num, x_cat):
        # Compute embeddings
        embedded = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        embedded = torch.cat(embedded, dim=1)

        # Combine numerical + embeddings
        x = torch.cat([x_num, embedded], dim=1)
        return self.mlp(x)
