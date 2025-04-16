import torch
import torch.nn.functional as F
import shap
import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from utils.baselines import lime_baseline, shap_baseline, GradCAM1D
from utils.models import MLPClassifier

model = MLPClassifier()  
background = torch.randn(100, input_dim)
test_samples = torch.randn(10, input_dim)
shap_vals = shap_baseline(model, background, test_samples)
#
explainer = lime_baseline(model, train_data_np, feature_names, class_names)
exp = explainer.explain_instance(test_samples_np[0], explainer.predict_fn)
exp.show_in_notebook()
#
cam = GradCAM1D(model, target_layer='conv1')
input_seq = torch.randn(1, channels, length)
heatmap = cam(input_seq, target_class=0)