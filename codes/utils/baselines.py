import torch
import torch.nn.functional as F
import shap
import numpy as np
from lime.lime_tabular import LimeTabularExplainer


def shap_baseline(model: torch.nn.Module,
                  background_data: torch.Tensor,
                  test_data: torch.Tensor) -> np.ndarray:
    """
    Compute SHAP values for a PyTorch model using DeepExplainer.

    Args:
        model: A trained model (eval mode recommended).
        background_data: Tensor of shape (M, ...), used as background for SHAP.
        test_data: Tensor of shape (N, ...), inputs to explain.

    Returns:
        shap_values: Array of SHAP values with shape matching test_data.
    """
    model.eval()
    # Ensure background and test are on CPU or same device
    background = background_data.to(next(model.parameters()).device)
    explainer = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(test_data.to(background.device))
    return np.array(shap_values)


def lime_baseline(model: torch.nn.Module,
                 train_data: np.ndarray,
                 feature_names: list[str],
                 class_names: list[str]) -> LimeTabularExplainer:
    """
    Create a LIME explainer for tabular data.

    Args:
        model: A trained PyTorch model for classification.
        train_data: Array of shape (M, D) used to fit the LIME explainer.
        feature_names: List of feature names (length D).
        class_names: List of class names (length C).

    Returns:
        explainer: A LimeTabularExplainer instance ready for explanations.
    """
    def predict_fn(x: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            inputs = torch.tensor(x, dtype=torch.float32, device=next(model.parameters()).device)
            logits = model(inputs)
            probs = F.softmax(logits, dim=1).cpu().numpy()
        return probs

    explainer = LimeTabularExplainer(
        training_data=train_data,
        feature_names=feature_names,
        class_names=class_names,
        discretize_continuous=True
    )
    explainer.predict_fn = predict_fn
    return explainer


class GradCAM1D:
    """
    Simple 1D Grad-CAM implementation for sequence models with conv layers.

    Usage:
        cam = GradCAM1D(model, target_layer_name)
        heatmap = cam(input_tensor, target_class)
    """
    def __init__(self, model: torch.nn.Module, target_layer: str):
        self.model = model
        self.target_layer = dict(model.named_modules())[target_layer]
        self.gradients = None
        self.activations = None

        # register hooks
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        # Save activations
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        # Save gradients w.r.t. activations
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, target_class: int) -> np.ndarray:
        """
        Compute Grad-CAM heatmap for a given input and target class.

        Args:
            x: Input tensor of shape (1, C, L) for sequence data.
            target_class: Index of the class to explain.

        Returns:
            heatmap: Numpy array of shape (L,), importance scores per position.
        """
        self.model.zero_grad()
        output = self.model(x)
        score = output[0, target_class]
        score.backward(retain_graph=True)

        # Compute weights: global-average-pooling of gradients
        weights = torch.mean(self.gradients, dim=-1, keepdim=True)  # shape (N_fmaps, 1)
        # Weighted combination of activations
        cam = torch.sum(weights * self.activations, dim=1)  # shape (1, L)
        heatmap = F.relu(cam).squeeze().cpu().numpy()

        # Normalize heatmap
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        return heatmap
