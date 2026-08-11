# Visualization of Neural Network Training

An interactive demo built specifically around **Section 5.6 (Backpropagation and Automatic Differentiation)** of MML (Mathematics for Machine Learning), Chapter 5 — Vector Calculus. Move the sliders (input, target, network seed) and watch the forward pass (blue) and backward pass (red) values update live on the computation graph, while the right-hand panel compares the analytic gradient against a numerical gradient to verify the implementation is correct.

## Demo

<img src="output.png" width="900"/>

## Background

The part of Chapter 5 I found most fascinating was Section 5.6 (backpropagation). I wanted to see, hands-on, how the differentiation, gradients, and chain rule covered in Sections 5.1–5.5 actually come together to form the core algorithm behind deep learning. So instead of trying to cram all of Chapter 5 into this project, I deliberately narrowed the scope to really dig into backpropagation alone.

I hand-implemented a tiny 2-layer network (input → hidden layer (tanh) → output) without any autodiff library, and used the XOR pattern — the classic example of something that can never be separated by a straight line — as example input, to also show why a hidden layer and a nonlinear activation function are necessary in the first place. The training loop that would actually use these gradients to update parameters (gradient descent) is Chapter 7 material, though, so it's deliberately left out here — this project focuses solely on exactly how the forward and backward passes are computed at a single, fixed set of parameters.

## Vector Calculus Concepts Used

- **Chain rule** (5.1.2, 5.2.2): every line of `backward()` chains a local derivative onto the gradient computed in the previous step
- **Multivariate chain rule and "reuse"** (5.2.2, eq. 5.53): `dL_df1 = dL_df2 @ self.A1` reuses an upstream gradient that was already computed, rather than recomputing it
- **Gradient checking** (5.3 remark): `numerical_gradient_check()` compares the analytic gradient against a finite-difference gradient, using the book's relative-error formula to verify the implementation
- **Forward/backward pass through a deep network** (5.6.1, eq. 5.111–5.118): `TinyNetwork.forward()` / `.backward()` implement the book's own notation directly ($f_0=x$, $f_i=\sigma_i(A_{i-1}f_{i-1}+b_{i-1})$, $L=\|y-f_K\|^2$)
- **Computation graphs and automatic differentiation** (5.6.2): the node-and-edge diagram in `demo3.py` visualizes the same computation-graph idea as the book's Figures 5.8/5.9 and Example 5.14

Deliberately excluded: **Section 5.4 (gradients of matrices, tensors)** was too abstract to represent in a compact 2D visual demo, and **using gradient descent to update parameters (Chapter 7)** falls outside Chapter 5's scope, so both were intentionally left out.

## Tech Stack

NumPy, Matplotlib, Gradio

## How to Run

```bash
pip install -r requirements.txt

# interactive demo -- forward/backward pass + gradient checking
python demo3.py
```

## What I Learned

The part of Chapter 5 I found most interesting was, in particular, the theory of backpropagation. I had a vague, abstract interest in deep learning before, but this was the first time I actually saw the underlying theory — learning the forward pass and the reasoning behind why backpropagation is so central to deep learning felt like theory and application finally coming together, which made it genuinely fun. For that reason, this project is built around backpropagation as its theme: rather than just applying formulas to solve problems, I wanted to implement backpropagation myself and visualize it, so I could build a more intuitive understanding of it beyond what the book alone covers.

**Hidden units and parameter magnitude.** As confirmed in the demo, as the number of hidden units increases, each individual parameter tends to contribute a smaller share to the final output. Fixing the seed at 4 and increasing only the number of hidden units from 2 to 8, I could clearly observe that the average magnitude of the parameter values got smaller. This comes from the fact that the output f2 is ultimately a weighted sum over the hidden units (Σ A1[i]·f1[i]) — as the number of hidden units grows, that sum is divided among more terms, so any single parameter's relative contribution to the final output naturally shrinks.

**Formulas vs. code.** The formulas in the book had a structure that was easy to follow — the heavy use of reuse and the chain rule made intuitive sense. But actually implementing it in code took longer than expected, due to extra intermediate calculations and a gap between the formulas and the code itself. The code made frequent use of outer products, and at first I couldn't see what an outer product had to do with differentiation at all. What I eventually understood was this: the chain rule only states the _principle_ — multiply the gradient by the local derivative for each parameter — and once you apply that principle to every element of a parameter matrix, the result takes the exact form of an outer product: multiplying one vector by each component of another and laying the results out as a table. The outer product doesn't define the chain rule; rather, carrying out the chain-rule computation happens to produce a result that coincides with an outer product, not by coincidence but by necessity. This is the kind of "principle vs. concrete operation" connection I want to get faster at recognizing next time.

## Limitations

- **Fixed single-hidden-layer architecture**: only supports a K=2 structure (2 inputs → a hidden layer of variable size → 1 output). The book's general formulas (5.111–5.118) hold for any K, but this demo only implements the simplest 2-layer case.
- **No training loop**: as noted above, this project covers only computing the gradient, and deliberately leaves out using it to update parameters.
