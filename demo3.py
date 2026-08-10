"""
app.py
------
Interactive Gradio demo built strictly on Chapter 5 content:
  - forward pass through a tiny 2-layer network (Sec. 5.6.1, eq. 5.112-5.113)
  - backward pass via hand-derived chain rule, with upstream-term reuse
    (Sec. 5.6.1, eq. 5.115-5.118)
  - gradient checking against finite differences (Sec. 5.3 remark)

Move the sliders below to change the input (x1, x2), the target y, the
random seed, or the number of hidden units -- the computation graph and
the gradient-check chart update immediately. No training loop is used
anywhere (that is Chapter 7 material).
"""

import numpy as np
import matplotlib.pyplot as plt
import gradio as gr

from network_backprop import TinyNetwork, numerical_gradient_check


def build_figure(x1, x2, y_true, seed, n_hidden):
    net = TinyNetwork(n_hidden=int(n_hidden), seed=int(seed))
    x = np.array([x1, x2], dtype=float)

    cache = net.forward(x)
    grads, trace = net.backward(cache, y_true)
    rel_err, analytic_flat, numeric_flat = numerical_gradient_check(net, x, y_true)

    fig = plt.figure(figsize=(13, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1])

    # ------------------------------------------------------------
    # Panel 1: computation graph (forward=blue, backward=red)
    # ------------------------------------------------------------
    ax0 = fig.add_subplot(gs[0])
    loss_val = net.loss(cache["f2"][0], y_true)
    ax0.set_title(
        f"Computation graph -- forward pass (blue) & backward pass (red)\n"
        f"input x=[{x1:.2f}, {x2:.2f}], target y={y_true:.2f}, loss={loss_val:.3f}",
        fontsize=10,
    )
    ax0.axis("off")

    n_hidden = int(n_hidden)
    input_pos = [(0.0, 0.75), (0.0, 0.25)]
    hidden_pos = [(0.5, 1.0 - i / max(n_hidden - 1, 1)) for i in range(n_hidden)]
    output_pos = [(1.0, 0.5)]

    for (ax0_, ay0) in input_pos:
        for (ax1_, ay1) in hidden_pos:
            ax0.plot([ax0_, ax1_], [ay0, ay1], color="lightgray", lw=0.5, zorder=1)
    for (ax1_, ay1) in hidden_pos:
        for (ax2_, ay2) in output_pos:
            ax0.plot([ax1_, ax2_], [ay1, ay2], color="lightgray", lw=0.5, zorder=1)

    labels_in = [f"x1\n{x1:.2f}", f"x2\n{x2:.2f}"]
    for (px, py), lab in zip(input_pos, labels_in):
        ax0.scatter([px], [py], s=550, color="#3B82F6", zorder=2)
        ax0.text(px, py, lab, ha="center", va="center", fontsize=7, color="white", zorder=3)

    dL_dz1 = trace[2][1]  # dL/dz1, one value per hidden unit
    for i, (px, py) in enumerate(hidden_pos):
        ax0.scatter([px], [py], s=520, color="#3B82F6", zorder=2)
        ax0.text(px, py, f"f1[{i}]\n{cache['f1'][i]:.2f}", ha="center", va="center",
                  fontsize=6.2, color="white", zorder=3)
        ax0.text(px + 0.09, py, f"dL/dz1={dL_dz1[i]:.2f}", ha="left", va="center",
                  fontsize=6.2, color="#DC2626", zorder=3)

    for (px, py) in output_pos:
        ax0.scatter([px], [py], s=650, color="#3B82F6", zorder=2)
        ax0.text(px, py, f"f2\n{cache['f2'][0]:.2f}", ha="center", va="center",
                  fontsize=7.5, color="white", zorder=3)
        ax0.text(px, py - 0.12, f"dL/df2={trace[0][1][0]:.2f}", ha="center", va="top",
                  fontsize=7, color="#DC2626", zorder=3)

    ax0.text(0.0, -0.22, "input x\n(eq. 5.112)", ha="center", fontsize=7.5)
    ax0.text(0.5, -0.22, "hidden: f1=tanh(A0 x+b0)\n(eq. 5.113)", ha="center", fontsize=7.5)
    ax0.text(1.0, -0.22, "output: f2=A1 f1+b1\n(eq. 5.113, K=2)", ha="center", fontsize=7.5)
    ax0.set_xlim(-0.25, 1.4)
    ax0.set_ylim(-0.4, 1.15)

    # ------------------------------------------------------------
    # Panel 2: gradient checking (Sec. 5.3 remark)
    # ------------------------------------------------------------
    ax1 = fig.add_subplot(gs[1])
    idx = np.arange(len(analytic_flat))
    width = 0.4
    ax1.bar(idx - width / 2, analytic_flat, width=width, label="analytic (backprop)", color="#3B82F6")
    ax1.bar(idx + width / 2, numeric_flat, width=width, label="numerical (finite diff.)", color="#F59E0B")
    ax1.set_title(
        f"Gradient check (Sec. 5.3 remark)\n"
        r"$\sqrt{\sum(dh_i-df_i)^2} \,/\, \sqrt{\sum(dh_i+df_i)^2}$"
        f" = {rel_err:.2e}",
        fontsize=10,
    )
    ax1.set_xlabel("parameter index (flattened A0, b0, A1, b1)")
    ax1.set_ylabel("gradient value")
    ax1.legend(fontsize=8)

    plt.tight_layout()
    return fig


with gr.Blocks(title="Backprop Computation Graph Explorer") as demo:
    gr.Markdown(
        "# Backprop Computation Graph Explorer\n"
        "MML Chapter 5.6 (Backpropagation & Automatic Differentiation) + "
        "5.3 (Gradient Checking), made interactive.\n\n"
        "Move the sliders to change the input, target, or network -- "
        "the forward pass (blue) and backward pass (red) update live. "
        "**No training loop is used**: this only inspects a single, fixed "
        "parameter setting at a time."
    )
    with gr.Row():
        x1 = gr.Slider(-1.0, 2.0, value=0.0, step=0.05, label="x1")
        x2 = gr.Slider(-1.0, 2.0, value=1.0, step=0.05, label="x2")
        y_true = gr.Slider(-2.0, 2.0, value=1.0, step=0.05, label="target y")
    with gr.Row():
        seed = gr.Slider(0, 20, value=4, step=1, label="random seed (network init)")
        n_hidden = gr.Slider(2, 8, value=6, step=1, label="# hidden units")

    plot = gr.Plot()

    for inp in (x1, x2, y_true, seed, n_hidden):
        inp.change(fn=build_figure, inputs=[x1, x2, y_true, seed, n_hidden], outputs=plot)

    demo.load(fn=build_figure, inputs=[x1, x2, y_true, seed, n_hidden], outputs=plot)


if __name__ == "__main__":
    demo.launch()