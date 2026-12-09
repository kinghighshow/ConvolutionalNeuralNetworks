import base64
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


class ResultsVisualizer:
    """Plotly figures for the before/after fine-tuning comparison."""

    PALETTE = {
        "Baseline": "#64748B",
        "FT4": "#2563EB",
        "FT8": "#7C3AED",
        "FT4_NoAug": "#EA580C",
        "VGG16": "#0F766E",
        "ResNet50": "#DB2777",
    }

    def __init__(self, export_dir=None, renderer="plotly_mimetype+png"):
        pio.renderers.default = renderer
        pio.templates["workshop"] = go.layout.Template(layout=dict(
            font=dict(family="Inter, Segoe UI, Arial", size=13, color="#0F172A"),
            title=dict(font=dict(size=19, color="#0F172A"), x=0.01, xanchor="left"),
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis=dict(showgrid=False, linecolor="#CBD5E1", ticks="outside", tickcolor="#CBD5E1"),
            yaxis=dict(gridcolor="#EEF2F7", zeroline=False, linecolor="#CBD5E1"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=60, r=30, t=90, b=55),
            hoverlabel=dict(font_size=12),
        ))
        pio.templates.default = "workshop"
        self.export_dir = Path(export_dir) if export_dir else None
        if self.export_dir:
            self.export_dir.mkdir(parents=True, exist_ok=True)

    def color(self, name):
        return self.PALETTE.get(name, "#334155")

    def _finish(self, fig, filename, width=1000, height=480):
        fig.update_layout(width=width, height=height)
        if self.export_dir:
            fig.write_image(self.export_dir / f"{filename}.png", scale=2)
        return fig

    def learning_curves(self, records):
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Accuracy", "Binary cross-entropy"), horizontal_spacing=0.09)
        for r in records:
            c = self.color(r.name)
            for col, key in ((1, "accuracy"), (2, "loss")):
                fig.add_trace(go.Scatter(x=r.epochs, y=r.history[key], mode="lines", name=f"{r.name} train",
                                         line=dict(color=c, width=2, dash="dot"), legendgroup=r.name,
                                         showlegend=col == 1), row=1, col=col)
                fig.add_trace(go.Scatter(x=r.epochs, y=r.history[f"val_{key}"], mode="lines+markers",
                                         name=f"{r.name} val", line=dict(color=c, width=3), marker=dict(size=6),
                                         legendgroup=r.name, showlegend=col == 1), row=1, col=col)
        fig.update_xaxes(title_text="Epoch", dtick=1)
        fig.update_yaxes(type="log", row=1, col=2)
        fig.update_layout(title="Training (dotted) vs validation (solid) for every model",
                          legend=dict(y=-0.18, yanchor="top"), margin=dict(t=90, b=140))
        return self._finish(fig, "learning_curves", height=600)

    def gap_chart(self, summary):
        names = list(summary.index)
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=(
            "Train − validation accuracy at best epoch (pp)", "Validation-loss rise after best epoch"))
        fig.add_trace(go.Bar(x=names, y=summary["acc_gap_pp"], marker_color=[self.color(n) for n in names],
                             text=[f"{v:+.2f}" for v in summary["acc_gap_pp"]], textposition="outside",
                             showlegend=False), row=1, col=1)
        fig.add_trace(go.Bar(x=names, y=summary["val_loss_rise_after_best"], marker_color=[self.color(n) for n in names],
                             text=[f"{v:+.3f}" for v in summary["val_loss_rise_after_best"]], textposition="outside",
                             showlegend=False), row=1, col=2)
        fig.update_yaxes(zeroline=True, zerolinecolor="#94A3B8")
        fig.update_layout(title="Overfitting signals")
        return self._finish(fig, "overfitting_signals", height=460)

    def metric_bars(self, table, metrics=("test_accuracy", "precision_dog", "recall_dog", "f1_dog", "roc_auc")):
        labels = {"test_accuracy": "Accuracy", "precision_dog": "Precision", "recall_dog": "Recall",
                  "f1_dog": "F1", "roc_auc": "ROC-AUC"}
        fig = go.Figure()
        for name, row in table.iterrows():
            fig.add_trace(go.Bar(name=name, x=[labels[m] for m in metrics], y=[100 * row[m] for m in metrics],
                                 marker_color=self.color(name), text=[f"{100 * row[m]:.2f}" for m in metrics],
                                 textposition="outside", textfont=dict(size=11)))
        low = 100 * min(table[list(metrics)].min().min(), 0.95) - 1.5
        fig.update_layout(barmode="group", title="Held-out test set (2,000 images): before vs after fine-tuning",
                          yaxis=dict(title="%", range=[low, 100.6]))
        return self._finish(fig, "test_metrics", height=500)

    def confusion_matrices(self, evaluator, names):
        fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, horizontal_spacing=0.05)
        for i, name in enumerate(names, start=1):
            cm = evaluator.confusion(name)
            fig.add_trace(go.Heatmap(z=cm, x=["pred cat", "pred dog"], y=["true cat", "true dog"],
                                     colorscale=[[0, "#F8FAFC"], [1, self.color(name)]], showscale=False,
                                     text=cm, texttemplate="<b>%{text}</b>", textfont=dict(size=16)), row=1, col=i)
            fig.update_yaxes(autorange="reversed", row=1, col=i, showticklabels=i == 1)
        fig.update_layout(title="Confusion matrices on the test set")
        return self._finish(fig, "confusion_matrices", width=1100, height=360)

    def roc_curves(self, evaluator, names):
        fig = go.Figure()
        for name in names:
            fpr, tpr = evaluator.roc(name)
            auc = evaluator.metrics(name)["roc_auc"]
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {auc:.4f})",
                                     line=dict(color=self.color(name), width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#CBD5E1", dash="dash"),
                                 showlegend=False))
        fig.update_layout(title="ROC curves (zoomed to the top-left corner)",
                          xaxis=dict(title="False positive rate", range=[0, 0.25]),
                          yaxis=dict(title="True positive rate", range=[0.75, 1.0]))
        return self._finish(fig, "roc_curves", width=800, height=520)

    def mistake_gallery(self, mistakes, title, columns=4):
        rows = int(np.ceil(len(mistakes) / columns))
        caption = [f"true {t} · P(dog) = {p:.4f}" for _, t, p in mistakes]
        fig = make_subplots(rows=rows, cols=columns, subplot_titles=caption, vertical_spacing=0.08, horizontal_spacing=0.02)
        for i, (path, _, _) in enumerate(mistakes):
            encoded = base64.b64encode(Path(path).read_bytes()).decode()
            r, c = divmod(i, columns)
            fig.add_trace(go.Image(source=f"data:image/jpeg;base64,{encoded}", hoverinfo="skip"), row=r + 1, col=c + 1)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        fig.update_annotations(font_size=12)
        fig.update_layout(title=title, margin=dict(l=10, r=10, t=90, b=10))
        return self._finish(fig, "most_confident_mistakes", width=1000, height=300 * rows + 80)

    def backbone_bars(self, summary, test_table):
        names = list(summary.index)
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                            subplot_titles=("Validation accuracy at best epoch (%)", "Test accuracy (%)"))
        fig.add_trace(go.Bar(x=names, y=100 * summary["val_acc_best"], marker_color=[self.color(n) for n in names],
                             text=[f"{100 * v:.2f}" for v in summary["val_acc_best"]], textposition="outside",
                             showlegend=False), row=1, col=1)
        fig.add_trace(go.Bar(x=names, y=100 * test_table.loc[names, "test_accuracy"], marker_color=[self.color(n) for n in names],
                             text=[f"{100 * v:.2f}" for v in test_table.loc[names, "test_accuracy"]], textposition="outside",
                             showlegend=False), row=1, col=2)
        fig.update_yaxes(range=[90, 100.5])
        fig.update_layout(title="Bonus: frozen VGG16 vs frozen ResNet50 (same head, no augmentation)")
        return self._finish(fig, "backbone_comparison", width=900, height=440)
