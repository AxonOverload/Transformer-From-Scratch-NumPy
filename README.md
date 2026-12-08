# Transformer-From-Scratch-NumPy
A full decoder-only Transformer built entirely in **NumPy**, including the forward pass, manual backpropagation, and Adam optimization.

The goal of this project was to understand how Transformers work internally by implementing their mathematical operations without relying on automatic differentiation frameworks.


## Features
- Byte Pair Encoding (BPE) tokenizer
- Token embeddings and positional encoding
- Scaled dot-product self-attention
- Multi-head attention
- Causal masking
- Layer normalization
- Residual connections
- Feed-forward network
- Manual backpropagation through all components
- Adam optimizer with bias correction
- Numerical gradient checking
- Training loop and loss calculation


## Architecture
the model follows a standard decoder-only Transformer architecture, particularly **Next-token Prediction**:

Input Text
    |
    v
BPE Tokenizer
    |
    v
Token Embeddings
    |
    v
Positional Encoding
    |
    v
Transformer Decoder Block
    |
    | Multi-Head Self-Attention
    | Residual Connection
    | Layer Normalization
    | Feed-Forward Network
    | Residual Connection
    | Layer Normalization
    |
    v
Output Projection
    |
    v
Softmax
    |
    v
Next-Token Prediction


## Gradient Checking
Numerical gradient checking was used to compare analytical gradients against finite-difference approximations
This helped validate the manually implemented backward pass.


## Training
The model successfully completed training on a tiny batch

#### training loss on the tiny batch
- Initial loss: 1.12
- Final loss: 0.0148

#### Example prediction:
- input context: Hello
- target: beautiful world
- prediction: beautiful world
