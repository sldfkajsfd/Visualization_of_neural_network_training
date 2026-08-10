"""
network_backprop.py
--------------------
A tiny neural network implemented by hand-coding the exact equations from
MML Chapter 5.6 (Backpropagation and Automatic Differentiation).

This module deliberately covers ONLY what Chapter 5 teaches:
  - how to compute a forward pass through a composed function (5.6.1)
  - how to compute its gradient via the chain rule, reusing upstream
    terms while walking backward through the graph (5.6.1, eq. 5.115-5.118)
  - how to verify that gradient numerically (5.3 remark, gradient checking)

It deliberately does NOT include an optimizer / training loop: using the
gradient to iteratively update parameters (gradient descent) is Chapter 7
(Continuous Optimization) material, not Chapter 5.

Book notation (Section 5.6.1):
    f_0 := x
    f_i := sigma_i(A_{i-1} f_{i-1} + b_{i-1}),  i = 1, ..., K   (5.113)
    L(theta) = || y - f_K(theta, x) ||^2                        (5.114)

We build a 2-layer network (K=2):
    Layer 1 (hidden): A0 (H x 2), b0 (H,)   -> f1 = tanh(A0 @ x + b0)
    Layer 2 (output): A1 (1 x H), b1 (1,)   -> f2 = A1 @ f1 + b1   (linear output)
"""

import numpy as np


class TinyNetwork:
    """A 2-layer MLP (input -> hidden(tanh) -> linear output) trained with
    manually-derived backpropagation, following MML eq. (5.111)-(5.118)."""

    def __init__(self, n_input=2, n_hidden=4, seed=0):
        rng = np.random.default_rng(seed)
        # Small random initialization, as is standard practice.
        self.A0 = rng.normal(scale=0.8, size=(n_hidden, n_input))  # (H, D)
        self.b0 = np.zeros(n_hidden)                               # (H,)
        self.A1 = rng.normal(scale=0.8, size=(1, n_hidden))        # (1, H)
        self.b1 = np.zeros(1)                                      # (1,)

    # ------------------------------------------------------------------
    # Forward pass -- eq. (5.112), (5.113)
    # ------------------------------------------------------------------
    def forward(self, x):
        """
        x: shape (D,) a single input sample.
        Returns a dict of every intermediate quantity, since backprop
        (5.115)-(5.118) needs to reuse them.
        """
        z1 = self.A0 @ x + self.b0        # pre-activation of hidden layer
        f1 = np.tanh(z1)                  # hidden activation, sigma_1 = tanh
        f2 = self.A1 @ f1 + self.b1       # output layer is linear, sigma_2 = identity
        return dict(x=x, z1=z1, f1=f1, f2=f2)

    def predict(self, x):
        return self.forward(x)["f2"][0]

    # ------------------------------------------------------------------
    # Loss -- eq. (5.114), single-sample squared loss L(theta) = (y - f_K)^2
    # ------------------------------------------------------------------
    @staticmethod
    def loss(y_pred, y_true):
        return float((y_true - y_pred) ** 2)

    # ------------------------------------------------------------------
    # Backward pass -- eq. (5.115)-(5.118), implemented by hand.
    # We walk from the OUTPUT layer back to the INPUT layer, reusing the
    # "upstream gradient" at every step (this reuse is the whole point of
    # backpropagation, as emphasized in the book).
    # ------------------------------------------------------------------
    def backward(self, cache, y_true):
        """
        Returns:
          grads: dict of gradients for every parameter (dA0, db0, dA1, db1)
          trace: list of (layer_name, upstream_gradient) for visualization,
                 mirroring the "orange/blue term" bookkeeping in the book.
        """
        x, z1, f1, f2 = cache["x"], cache["z1"], cache["f1"], cache["f2"]
        trace = []

        # --- Step 1: dL/df2  (this is "dL/df_K" in the book's notation) ---
        # L = (y - f2)^2  =>  dL/df2 = -2 (y - f2)
        dL_df2 = -2.0 * (y_true - f2)                      # shape (1,)
        trace.append(("dL/df2 (loss gradient at output)", dL_df2.copy()))

        # --- Step 2: gradients of the OUTPUT layer parameters (theta_{K-1}) ---
        # f2 = A1 @ f1 + b1
        # dL/dA1 = dL/df2 * df2/dA1 = dL/df2 (outer) f1     -- eq. (5.106)-style
        dA1 = np.outer(dL_df2, f1)                          # shape (1, H)
        db1 = dL_df2.copy()                                 # shape (1,)

        # --- Step 3: propagate gradient BACKWARD through the output layer ---
        # This upstream term is REUSED for every earlier parameter
        # (this is exactly the "reuse" insight of eq. 5.115-5.118).
        # df2/df1 = A1   =>   dL/df1 = dL/df2 @ A1
        dL_df1 = dL_df2 @ self.A1                            # shape (H,)
        trace.append(("dL/df1 (propagated through output layer)", dL_df1.copy()))

        # --- Step 4: propagate through tanh activation ---
        # f1 = tanh(z1)  =>  df1/dz1 = 1 - tanh(z1)^2 = 1 - f1^2  (diagonal Jacobian,
        # since tanh is applied element-wise -- same structure as Exercise 5.8c)
        dL_dz1 = dL_df1 * (1.0 - f1 ** 2)                    # shape (H,)
        trace.append(("dL/dz1 (through tanh activation)", dL_dz1.copy()))

        # --- Step 5: gradients of the HIDDEN layer parameters (theta_0) ---
        # z1 = A0 @ x + b0
        dA0 = np.outer(dL_dz1, x)                            # shape (H, D)
        db0 = dL_dz1.copy()                                  # shape (H,)

        grads = dict(dA0=dA0, db0=db0, dA1=dA1, db1=db1)
        return grads, trace

    # ------------------------------------------------------------------
    # Flatten / unflatten parameters -- used only for numerical gradient
    # checking below (Section 5.3 remark).
    # ------------------------------------------------------------------
    def get_params(self):
        return [self.A0, self.b0, self.A1, self.b1]

    def set_params(self, params):
        self.A0, self.b0, self.A1, self.b1 = params


# ----------------------------------------------------------------------
# Section 5.3 Remark: Gradient checking via finite differences.
# We perturb ONE scalar parameter at a time by +-h and compare the
# numerical difference quotient (5.39) against our hand-derived
# analytic gradient from backward().
# ----------------------------------------------------------------------
def numerical_gradient_check(net, x, y_true, h=1e-4):
    """
    Returns the relative error between analytic (backprop) and numerical
    (finite-difference) gradients, using the exact formula from the
    book's Section 5.3 remark:
        sqrt( sum((dh_i - df_i)^2) ) / sqrt( sum((dh_i + df_i)^2) )
    """
    cache = net.forward(x)
    analytic_grads, _ = net.backward(cache, y_true)
    analytic_flat = np.concatenate([
        analytic_grads["dA0"].ravel(), analytic_grads["db0"].ravel(),
        analytic_grads["dA1"].ravel(), analytic_grads["db1"].ravel(),
    ])

    numeric_flat = []
    params = net.get_params()
    for p in params:
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            orig = p[idx]

            p[idx] = orig + h
            loss_plus = net.loss(net.forward(x)["f2"][0], y_true)

            p[idx] = orig - h
            loss_minus = net.loss(net.forward(x)["f2"][0], y_true)

            p[idx] = orig  # restore
            numeric_flat.append((loss_plus - loss_minus) / (2 * h))

    numeric_flat = np.array(numeric_flat)
    num = np.linalg.norm(analytic_flat - numeric_flat)
    den = np.linalg.norm(analytic_flat) + np.linalg.norm(numeric_flat)
    rel_error = num / den if den > 0 else 0.0
    return rel_error, analytic_flat, numeric_flat


# ----------------------------------------------------------------------
# Toy dataset: XOR pattern (NOT linearly separable). Used only as
# illustrative example inputs to inspect forward/backward computation --
# NOT for training (training via gradient descent is Chapter 7 material).
# ----------------------------------------------------------------------
def xor_dataset():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    Y = np.array([0, 1, 1, 0], dtype=float)  # XOR labels
    return X, Y