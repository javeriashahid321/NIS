# import streamlit as st
# import torch
# import pandas as pd
# import matplotlib.pyplot as plt
# import networkx as nx
# from torch_geometric.explain import Explainer, GNNExplainer
# from torch_geometric.utils import to_networkx
# from data_preprocessing import preprocess_uploaded_csv
# from graph_builder import build_graph
# from gnn_model import GCN_NIDS
# from xai_explainers import explain_with_shap

# st.title("Explainable SDN Intrusion Detection (GNN + XAI)")

# uploaded_file = st.file_uploader("Upload new SDN traffic data (.csv)", type="csv")
# if uploaded_file:
#     df = pd.read_csv(uploaded_file)
#     X_scaled, y, le, numeric_cols = preprocess_uploaded_csv(df, label_col="class")
#     st.write("Numeric features sample", pd.DataFrame(X_scaled, columns=numeric_cols).head())

#     input_dim = X_scaled.shape[1]
#     output_dim = len(le.classes_) if le else 3
#     data = build_graph(X_scaled, y)
#     model = GCN_NIDS(input_dim, 64, output_dim)
#     model.eval()
#     with torch.no_grad():
#         preds = model(data.x, data.edge_index)
#     pred_labels = preds.argmax(dim=1).cpu().numpy()
#     if le:
#         pred_labels_named = le.inverse_transform(pred_labels)
#         st.write("Predicted categories", pred_labels_named[:10])
#     else:
#         st.write("Predicted numeric categories", pred_labels[:10])

#     st.header("GNN Explanations & Interactive Visualizations")
#     node_idx = st.slider("Select Node Index", 0, len(data.x)-1, 0)
#     explainer = Explainer(
#         model=model,
#         algorithm=GNNExplainer(epochs=100),
#         explanation_type="model",
#         node_mask_type="attributes",
#         edge_mask_type="object",
#         model_config=dict(
#             mode="multiclass_classification",
#             task_level="node",
#             return_type="log_probs"
#         )
#     )
#     explanation = explainer(data.x, data.edge_index, index=node_idx)
#     importance = explanation.node_mask[node_idx].cpu().numpy()
#     result_df = pd.DataFrame({"Feature": numeric_cols, "Importance": importance})
#     result_df = result_df.sort_values("Importance", ascending=False)
#     st.subheader(f"Feature Importance (Node {node_idx})")
#     st.dataframe(result_df)
#     fig, ax = plt.subplots(figsize=(10, 4))
#     ax.bar(result_df["Feature"], result_df["Importance"])
#     ax.set_xticklabels(result_df["Feature"], rotation=90)
#     ax.set_ylabel("Importance")
#     ax.set_title(f"Feature Importance for Node {node_idx}")
#     st.pyplot(fig)

#     # Edge importance chart
#     if hasattr(explanation, "edge_mask"):
#         edgemask = explanation.edge_mask.cpu().numpy()
#         if len(edgemask) > 0:
#             topk = min(10, len(edgemask))
#             idx_sort = edgemask.argsort()[-topk:][::-1]
#             fig2, ax2 = plt.subplots(figsize=(7, 4))
#             ax2.bar(range(topk), edgemask[idx_sort])
#             ax2.set_xticks(range(topk))
#             ax2.set_xticklabels([f"{i}" for i in idx_sort])
#             ax2.set_title("Top Edge Importances")
#             ax2.set_ylabel("Importance")
#             st.pyplot(fig2)

#     st.subheader("Network Graph Visualization (Neighborhood Only)")
#     G = to_networkx(data, to_undirected=True)
#     neighbors = list(G.neighbors(node_idx))
#     sub_nodes = [node_idx] + neighbors
#     subgraph = G.subgraph(sub_nodes)
#     plt.figure(figsize=(6, 6))
#     node_colors = ['red' if n == node_idx else 'blue' for n in subgraph.nodes]
#     nx.draw(subgraph, node_color=node_colors, with_labels=True, node_size=120)
#     st.pyplot(plt.gcf())

#     if explanation.node_mask.ndim == 2 and explanation.node_mask.shape[0] > 1:
#         st.subheader("Feature Importance Heatmap (All Nodes)")
#         fig3, ax3 = plt.subplots(figsize=(10, 6))
#         im = ax3.imshow(explanation.node_mask.cpu().numpy(), aspect="auto", cmap="YlGnBu")
#         plt.colorbar(im, ax=ax3, label="Importance")
#         ax3.set_xlabel("Feature Index")
#         ax3.set_ylabel("Node Index")
#         ax3.set_title("Feature Importance Heatmap")
#         st.pyplot(fig3)

#     import shap
#     background = X_scaled[:100] if X_scaled.shape[0] > 100 else X_scaled
#     if st.button("Show SHAP Global Feature Plot"):
#         shap_values = explain_with_shap(model, background, X_scaled, numeric_cols)
#         shap.summary_plot(shap_values, features=X_scaled, feature_names=numeric_cols, show=False)
#         st.pyplot(plt.gcf())

#     if le:
#         node_label = pred_labels_named[node_idx]
#         attack_type = "Normal" if node_label.lower() == "normal" else "Attack"
#         attack_category = node_label if attack_type == "Attack" else "Non-attack"
#     else:
#         node_label = pred_labels[node_idx]
#         attack_type = "Normal" if node_label == 0 else "Attack"
#         attack_category = str(node_label) if attack_type == "Attack" else "Non-attack"

#     top_features = result_df["Feature"].values[:2]
#     top_features_importance = [f"{feat} ({round(val, 2)})" for feat, val in zip(top_features, result_df["Importance"].values[:2])]
#     cause = ", ".join(top_features_importance) if attack_type == "Attack" else "N/A"

#     important_edge = (
#         int(explanation.edge_mask.argmax())
#         if hasattr(explanation, "edge_mask") and len(explanation.edge_mask) > 0
#         else "N/A"
#     )
#     confidence = round(torch.softmax(preds[node_idx], dim=-1).max().item(), 2)

#     summary_df = pd.DataFrame({
#         "Node": [node_idx],
#         "Attack Type": [attack_type],
#         "Attack Category": [attack_category],
#         "Top Cause Features": [cause],
#         "Important Edge": [important_edge],
#         "Confidence": [confidence]
#     })
#     st.subheader("Node Summary Table")
#     st.dataframe(summary_df)
import streamlit as st
import torch
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import to_networkx
from data_preprocessing import preprocess_uploaded_csv
from graph_builder import build_graph
from gnn_model import GCN_NIDS
from xai_explainers import explain_with_shap

st.title("Explainable SDN Intrusion Detection (GNN + XAI)")

uploaded_file = st.file_uploader("Upload new SDN traffic data (.csv)", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    X_scaled, y, le, numeric_cols = preprocess_uploaded_csv(df, label_col="class")

    st.write("Numeric features sample", pd.DataFrame(X_scaled, columns=numeric_cols).head())
    input_dim = X_scaled.shape[1]
    output_dim = len(le.classes_) if le else 3
    data = build_graph(X_scaled, y)
    model = GCN_NIDS(input_dim, 64, output_dim)
    model.eval()

    with torch.no_grad():
        preds = model(data.x, data.edge_index)
    pred_labels = preds.argmax(dim=1).cpu().numpy()
    if le:
        pred_labels_named = le.inverse_transform(pred_labels)
        st.write("Predicted categories", pred_labels_named[:10])
    else:
        st.write("Predicted numeric categories", pred_labels[:10])

    st.header("GNN Explanations & Interactive Visualizations")
    node_idx = st.slider("Select Node Index", 0, len(data.x)-1, 0)
    
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=100),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="log_probs"
        )
    )
    explanation = explainer(data.x, data.edge_index, index=node_idx)
    importance = explanation.node_mask[node_idx].cpu().numpy()
    result_df = pd.DataFrame({"Feature": numeric_cols, "Importance": importance})
    result_df = result_df.sort_values("Importance", ascending=False)
    st.subheader(f"Feature Importance (Node {node_idx})")
    st.dataframe(result_df)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(result_df["Feature"], result_df["Importance"])
    ax.set_xticklabels(result_df["Feature"], rotation=90)
    ax.set_ylabel("Importance")
    ax.set_title(f"Feature Importance for Node {node_idx}")
    st.pyplot(fig)

    # Edge importance chart
    if hasattr(explanation, "edge_mask"):
        edgemask = explanation.edge_mask.cpu().numpy()
        if len(edgemask) > 0:
            topk = min(10, len(edgemask))
            idx_sort = edgemask.argsort()[-topk:][::-1]
            fig2, ax2 = plt.subplots(figsize=(7, 4))
            ax2.bar(range(topk), edgemask[idx_sort])
            ax2.set_xticks(range(topk))
            ax2.set_xticklabels([f"{i}" for i in idx_sort])
            ax2.set_title("Top Edge Importances")
            ax2.set_ylabel("Importance")
            st.pyplot(fig2)

    # Neighborhood-only Network graph visualization
    st.subheader("Network Graph Visualization (Neighborhood Only)")
    G = to_networkx(data, to_undirected=True)
    neighbors = list(G.neighbors(node_idx))
    sub_nodes = [node_idx] + neighbors
    subgraph = G.subgraph(sub_nodes)

    plt.figure(figsize=(6, 6))
    node_colors = ['red' if n == node_idx else 'blue' for n in subgraph.nodes]
    nx.draw(subgraph, node_color=node_colors, with_labels=True, node_size=120)
    st.pyplot(plt.gcf())

    if explanation.node_mask.ndim == 2 and explanation.node_mask.shape[0] > 1:
        st.subheader("Feature Importance Heatmap (All Nodes)")
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        im = ax3.imshow(explanation.node_mask.cpu().numpy(), aspect="auto", cmap="YlGnBu")
        plt.colorbar(im, ax=ax3, label="Importance")
        ax3.set_xlabel("Feature Index")
        ax3.set_ylabel("Node Index")
        ax3.set_title("Feature Importance Heatmap")
        st.pyplot(fig3)

    import shap
    background = X_scaled[:100] if X_scaled.shape[0] > 100 else X_scaled
    if st.button("Show SHAP Global Feature Plot"):
        shap_values = explain_with_shap(model, data.edge_index, background, X_scaled, numeric_cols)

        shap.summary_plot(shap_values, features=X_scaled, feature_names=numeric_cols, show=False)
        st.pyplot(plt.gcf())

    if le:
        node_label = pred_labels_named[node_idx]
        attack_type = "Normal" if node_label.lower() == "normal" else "Attack"
        attack_category = node_label if attack_type == "Attack" else "Non-attack"
    else:
        node_label = pred_labels[node_idx]
        attack_type = "Normal" if node_label == 0 else "Attack"
        attack_category = str(node_label) if attack_type == "Attack" else "Non-attack"

    top_features = result_df["Feature"].values[:2]
    top_features_importance = [f"{feat} ({round(val, 2)})" for feat, val in zip(top_features, result_df["Importance"].values[:2])]
    cause = ", ".join(top_features_importance) if attack_type == "Attack" else "N/A"

    important_edge = (
        int(explanation.edge_mask.argmax())
        if hasattr(explanation, "edge_mask") and len(explanation.edge_mask) > 0
        else "N/A"
    )
    confidence = round(torch.softmax(preds[node_idx], dim=-1).max().item(), 2)

    summary_df = pd.DataFrame({
        "Node": [node_idx],
        "Attack Type": [attack_type],
        "Attack Category": [attack_category],
        "Top Cause Features": [cause],
        "Important Edge": [important_edge],
        "Confidence": [confidence]
    })
    st.subheader("Node Summary Table")
    st.dataframe(summary_df)
