import torch
from torch_geometric.data import Data
from scipy.spatial.distance import cdist

def build_graph(X, y=None, threshold=0.5):
    # By default, connect every node to itself (no real edges for quick test)
    num_nodes = X.shape[0]
    edge_index = torch.arange(num_nodes, dtype=torch.long).unsqueeze(0).repeat(2, 1)
    x = torch.tensor(X, dtype=torch.float)
    if y is not None:
        y = torch.tensor(y, dtype=torch.long)
        return Data(x=x, edge_index=edge_index, y=y)
    return Data(x=x, edge_index=edge_index)
