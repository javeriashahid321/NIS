import shap
import torch
import numpy as np

class GCN_SHAP_Wrapper:
    def __init__(self, model, edge_index):
        self.model = model
        self.edge_index = edge_index

    def __call__(self, x):
        # Convert numpy array to torch tensor if needed
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32)
        # Model may expect a batch; adjust if needed
        if len(x.shape) == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            output = self.model(x, self.edge_index)
        # Convert output to numpy for SHAP compatibility
        return output.cpu().numpy()

def explain_with_shap(model, edge_index, background, X_sample, feature_names):
    """
    Uses SHAP to explain GNN model predictions.
    Args:
        model: GCN/Geometric model (PyTorch Geometric Style)
        edge_index: Graph edges tensor, required by model.forward
        background: Background data for SHAP
        X_sample: Sample to explain (features)
        feature_names: List of feature names for display
    """
    wrapped_model = GCN_SHAP_Wrapper(model, edge_index)
    explainer = shap.Explainer(wrapped_model, background)
    shap_values = explainer(X_sample)
    shap.summary_plot(shap_values, features=X_sample, feature_names=feature_names, show=False)
    return shap_values
