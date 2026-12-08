import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt


text = "Hello beautiful world"
words = text.split()

corpus = [tuple(word) + ('</w>',) for word in words]
#print(corpus)


def get_pair_counts(corpus):
    pair_counts = defaultdict(int)
    for word in corpus:
        for i in range(len(word)-1):
            pair = (word[i], word[i+1])
            pair_counts[pair] += 1
    return pair_counts

#print(get_pair_counts(corpus))


def merege_pair(pair,corpus):
    new_corpus = []
    for word in corpus:
        new_word = []

        i = 0
        while i < len(word):
            if i < len(word) -1 and (word[i], word[i+1]) == pair:
                new_word.append(word[i] + word[i+1])
                i +=2
            else:
                new_word.append(word[i])
                i += 1
        new_corpus.append(tuple(new_word))
    return new_corpus

#print(merege_pair(('l', 'a'), corpus))


num_merges = 20
merges = []

for i in range(num_merges):
    pair_counts = get_pair_counts(corpus)
    if not pair_counts:
        break
    best_pair = max(pair_counts, key=pair_counts.get)
    merges.append(best_pair)
    corpus = merege_pair(best_pair, corpus)
#print(corpus)
#print(merges)


vocab = set()
for word in corpus:
    for symbol in word:
        vocab.add(symbol)

vocab = sorted(vocab)
vocab_size = len(vocab)

symbol_to_id = {symbol: id for id,symbol in enumerate(vocab)}
id_to_symbol = {id: symbol for id,symbol in enumerate(vocab)}
#print(symbol_to_id)
#print(id_to_symbol)


def bpe_tokenize(word,merges):
    symbols = list(word) + ['</w>']
    for pair in merges:
        i = 0
        new_symbols = []
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i+1]) == pair:
                new_symbols.append(symbols[i] + symbols[i+1])
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        symbols = new_symbols
    return symbols

#print(bpe_tokenize("Hello", merges))
#print(bpe_tokenize("tokenization", merges))
#print(bpe_tokenize("wow", merges))
         



token_ids = [[symbol_to_id[symbol] for symbol in word] for word in corpus]
#print(token_ids)
flat_token_ids = [token_id for sublist in token_ids for token_id in sublist]

inputs = flat_token_ids[:-1]
targets = flat_token_ids[1:]

seq_len = len(inputs)
d_size = 8

np.random.seed(42)

embedding_matrix = np.random.rand(vocab_size, d_size)

emb_out = embedding_matrix[inputs]
#print(emb_out.shape)


def poisitional_encoding(seq_len, d_size):
    pos_enc = np.zeros((seq_len, d_size))
    for i in range(seq_len):
        for k in range(d_size//2):
            omega = 1/(1000**(2*k/d_size))     
            pos_enc[i, 2*k] = np.sin(i*omega)
            pos_enc[i, 2*k+1] = np.cos(i*omega)
    return pos_enc
#print(poisitional_encoding(seq_len, d_size)) 
      
pe = poisitional_encoding(seq_len, d_size)
#print(pe.shape)

x = emb_out + pe 
#print(x.shape)






def softmax(x):
    exp_x = np.exp(x-np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True) 



def attention(Q, K, V):
    d_k = Q.shape[1]
    T = Q.shape[0]
    mask = np.triu(np.ones((T,T)),k=1).astype(bool) #causal mask
    scale = np.sqrt(d_k)
    scores = Q @ K.T / scale
    scores = np.where(mask, -np.inf, scores)
    weights = softmax(scores)
    output = weights @ V
    cache = (Q, K, V, weights, mask, scale)
    return output, cache




def multi_head_attention(x, Q_w, K_w, V_w, O_w, num_heads):
    Q = x @ Q_w
    K = x @ K_w
    V = x @ V_w

    Q_heads = np.split(Q, num_heads, axis=1)
    K_heads = np.split(K, num_heads, axis=1)
    V_heads = np.split(V, num_heads, axis=1)

    outputs = []
    head_cache = []

    for i in range(num_heads):
        output, cache = attention(Q_heads[i], K_heads[i], V_heads[i])
        outputs.append(output)
        head_cache.append(cache)
    concat = np.concatenate(outputs, axis=1)
    out = concat @ O_w
    cache = (x, Q_w, K_w, V_w, O_w, head_cache, concat, num_heads)
    return out, cache




def layer_norm(x,gamma,beta,eps=1e-8):
    mean = np.mean(x, axis=1, keepdims=True)
    x_centered = x - mean
    var = np.var(x, axis=1, keepdims=True)
    inv_std = 1 / np.sqrt(var + eps)
    x_hat = x_centered * inv_std
    out = gamma * x_hat + beta

    cache = (x_centered,x_hat, inv_std, gamma)
    return out,cache




def ffn(x, W1,b1,W2,b2):
   z1 = x @ W1 + b1
   h = np.maximum(0,z1) #ReLU
   final_out = h @ W2 + b2
   cache = (x, z1, h)
   return final_out, cache





def decoder_block(x, params, num_heads):
    attn_out, attn_cache = multi_head_attention(x, params['Q_w'], params['K_w'], params['V_w'], params['O_w'], num_heads)
    res1 = x + attn_out
    h1, ln1_cache = layer_norm(res1, params['gamma'], params['beta']) # residual connection

    ffn_out, ffn_cache = ffn(h1, params['W1'], params['b1'], params['W2'], params['b2'])
    res2 = h1 + ffn_out
    out, ln2_cache = layer_norm(res2, params['gamma'], params['beta']) # residual connection
    cache = (attn_cache, ln1_cache, ffn_cache, ln2_cache)
    return out, cache



num_heads = 2
d_ff = 16

params = {
    'Q_w': np.random.randn(d_size, d_size),
    'K_w': np.random.randn(d_size, d_size),
    'V_w': np.random.randn(d_size, d_size),
    'O_w': np.random.randn(d_size, d_size),
    'gamma': np.ones(d_size),
    'beta': np.zeros(d_size),
    'W1': np.random.randn(d_size, d_ff),
    'b1': np.random.randn(d_ff),
    'W2': np.random.randn(d_ff, d_size),
    'b2': np.random.randn(d_size)
}

output, cache = decoder_block(x, params, num_heads)
#print(output.shape) #(seq_len, d_size)





W_out = np.random.randn(d_size, vocab_size) * 0.01
b_out = np.zeros(vocab_size)

logits = output @ W_out + b_out
#print(logits.shape) #(seq_len, vocab_size)




def cross_entropy_loss(logits, targets):
    probs = softmax(logits)
    n = logits.shape[0]
    loss = -np.mean(np.log(probs[np.arange(n), targets])+1e-8)
    return loss, probs




def output_head_backward(probs,targets,x_final,W_out):

    T = probs.shape[0]
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(T), targets] = 1

    dlogits = (probs - one_hot) / T
    dW_out = x_final.T @ dlogits
    db_out = np.sum(dlogits, axis=0)
    dx_final = dlogits @ W_out.T

    return dx_final, dW_out, db_out




def layer_norm_backprop(dout, cache):
    x_centered, x_hat, inv_std, gamma = cache
    _, D = dout.shape

    dbeta = np.sum(dout, axis=0)
    dgamma = np.sum(dout * x_hat, axis=0)

    dx_hat = dout * gamma
    c1 = np.sum(dx_hat , axis=1, keepdims=True)
    c2 = np.sum(dx_hat * x_centered, axis=1, keepdims=True)

    dx = (inv_std * dx_hat - (c1 *inv_std)/D - (c2 * (inv_std**3) * x_centered)/D)

    return dx, dgamma, dbeta




def ffn_backprop(dout, cache, W1, W2):
    x, z1, h = cache

    dW2 = h.T @ dout
    db2 = np.sum(dout, axis=0)    

    dh = dout @ W2.T
    dz1 = dh * (z1 > 0).astype(dout.dtype)
    dW1 = x.T @ dz1
    db1 = np.sum(dz1, axis=0)
    dx = dz1 @ W1.T

    return dx,dW1, db1, dW2, db2 




def attention_backprop(dout, head_cache):
    Q, K, V, weights, mask, scale = head_cache

    dV = weights.T @ dout
    dweights = dout @ V.T

    dot_w = np.sum(dweights * weights, axis=1, keepdims=True)
    dscores = weights * (dweights - dot_w)

    dscores = np.where(mask,0.0, dscores)

    ds = dscores / scale
    dQ = ds @ K
    dK = ds.T @ Q

    return dQ, dK, dV




def multi_head_attention_backprop(dout, cache):
    x, Q_w, K_w, V_w, O_w, head_cache, concat, num_heads = cache

    dconcat = dout @ O_w.T
    dO_w = concat.T @ dout

    concat_heads = np.split(dconcat, num_heads, axis=1)
    dQ_heads, dK_heads, dV_heads = [], [], []   

    for i in range(num_heads):
        dQ_i, dK_i, dV_i = attention_backprop(concat_heads[i], head_cache[i])
        dQ_heads.append(dQ_i)
        dK_heads.append(dK_i)
        dV_heads.append(dV_i)

    dQ = np.concatenate(dQ_heads, axis=1)
    dK = np.concatenate(dK_heads, axis=1)
    dV = np.concatenate(dV_heads, axis=1)

    d_Q_w = x.T @ dQ
    d_K_w = x.T @ dK
    d_V_w = x.T @ dV

    dx = dQ @ Q_w.T + dK @ K_w.T + dV @ V_w.T


    grads = {
        'dQ_w': d_Q_w,
        'dK_w': d_K_w,
        'dV_w': d_V_w,
        'dO_w': dO_w
    }

    return dx, grads




def embedding_backprop(dout, embedding_matrix, inputs):
    dE = np.zeros_like(embedding_matrix)
    np.add.at(dE, inputs, dout)
    return dE




def decoder_block_backprop(dout, cache, params):
    attn_cache, ln1_cache, ffn_cache, ln2_cache = cache

    dres2, dgamma2, dbeta2 = layer_norm_backprop(dout, ln2_cache)

    dffn_out = dres2
    dh1_from_res2 = dres2

    dh1_from_ffn, dW1, db1, dW2, db2 = ffn_backprop(dffn_out, ffn_cache, params['W1'], params['W2'])
    dh1 = dh1_from_res2 + dh1_from_ffn

    dres1, dgamma1, dbeta1 = layer_norm_backprop(dh1, ln1_cache)

    dattn_out = dres1
    dx_from_res1 = dres1

    dx_from_attn, grads_attn = multi_head_attention_backprop(dattn_out, attn_cache)

    dx = dx_from_res1 + dx_from_attn

    grads = {
        'Q_w': grads_attn['dQ_w'],
        'K_w': grads_attn['dK_w'],
        'V_w': grads_attn['dV_w'],
        'O_w': grads_attn['dO_w'],
        'gamma': dgamma1 + dgamma2,
        'beta': dbeta1 + dbeta2,
        'W1': dW1,
        'b1': db1,
        'W2': dW2,
        'b2': db2,
    }

    return dx, grads










#Gradient checking
def ce_loss(logits, targets):
  probs = softmax(logits)
  n = logits.shape[0]
  safe_probs = np.clip(probs[np.arange(n), targets], 1e-12, 1.0)
  loss = -np.mean(np.log(safe_probs))
  return loss, probs


def forward_only(x, params, W_out, b_out):
    out,_ = decoder_block(x, params, num_heads)
    logits = out @ W_out + b_out
    loss, _ = ce_loss(logits, targets)
    return loss



def numerical_grad(loss_fn, param, eps=1e-6):
  grad_num = np.zeros_like(param, dtype=np.float64)

  if param.ndim == 1:
    for i in range(param.shape[0]):
      orig = param[i]

      param[i] = orig + eps
      loss_plus = loss_fn()

      param[i] = orig - eps
      loss_minus = loss_fn()

      param[i] = orig
      grad_num[i] = (loss_plus - loss_minus) / (2.0 * eps)

  elif param.ndim == 2:
      for i in range(param.shape[0]):
          for j in range(param.shape[1]):
              
              orig = param[i,j]
              param[i,j] = orig + eps
              loss_plus = loss_fn()

              param[i,j] = orig - eps
              loss_minus = loss_fn()

              param[i,j] = orig
              grad_num[i,j] = (loss_plus - loss_minus) / (2.0 * eps)

  return grad_num


def rel_error(ana, num):
  denom = np.maximum(np.abs(ana) + np.abs(num), 1e-8)
  return np.max(np.abs(ana-num) / denom)


#Double precision
embedding_matrix = embedding_matrix.astype(np.float64)
pe = pe.astype(np.float64)
x = (embedding_matrix[inputs] + pe).astype(np.float64)

for k in params:
  params[k] = params[k].astype(np.float64)

W_out = W_out.astype(np.float64)
b_out = b_out.astype(np.float64)

#Analytical forward
output, cache = decoder_block(x, params, num_heads)
logits = output @ W_out + b_out
loss, probs = ce_loss(logits, targets)

#Analytical backward
dx_final, dW_out, db_out = output_head_backward(probs, targets, output, W_out)
dx, block_grads = decoder_block_backprop(dx_final, cache, params)
dE = embedding_backprop(dx, embedding_matrix, inputs)


loss_fn_block = lambda: forward_only(x, params, W_out, b_out)

for k in params:
  num_g = numerical_grad(loss_fn_block, params[k])
  #print(f"{k} max rel err: {rel_error(block_grads[k], num_g):.2e}")
#print(f"W_out max rel err: {rel_error(dW_out, numerical_grad(loss_fn_block, W_out)):.2e}")
#print(f"b_out max rel err: {rel_error(db_out, numerical_grad(loss_fn_block, b_out)):.2e}")








def adam_init(embedding_matrix, params, W_out, b_out):

    m = {"emb": np.zeros_like(embedding_matrix, dtype=(np.float64)),
         "W_out": np.zeros_like(W_out, dtype=(np.float64)),
         "b_out": np.zeros_like(b_out, dtype=(np.float64))}
    
    v = {"emb": np.zeros_like(embedding_matrix, dtype=(np.float64)),
         "W_out": np.zeros_like(W_out, dtype=(np.float64)),
         "b_out": np.zeros_like(b_out, dtype=(np.float64))}

    for k, p in params.items():
        m[k] = np.zeros_like(p, dtype=(np.float64))
        v[k] = np.zeros_like(p, dtype=(np.float64))

    return m, v



def adam_update(param, grads, m, v, t, lr= 0.001, beta1=0.9, beta2=0.999, eps=1e-8):
    m[:] = beta1 * m + (1-beta1) * grads
    v[:] = beta2 * v + (1-beta2) * grads**2

    m_hat = m / (1-beta1**t)
    v_hat = v / (1-beta2**t)

    param -= lr * m_hat / np.sqrt(v_hat + eps)



lr = 0.001
steps= 500
m,v = adam_init(embedding_matrix, params, W_out, b_out)

losses = []

for step in range(steps):
    t = step + 1

    emb_out = embedding_matrix[inputs]
    x = emb_out + pe
    output, cache = decoder_block(x, params, num_heads)
    logits = output @ W_out + b_out
    loss, probs = cross_entropy_loss(logits, targets)

    losses.append(loss)
    
    dx_final, dW_out, db_out = output_head_backward(probs, targets, output, W_out)
    dx, block_grads = decoder_block_backprop(dx_final, cache, params)
    dE = embedding_backprop(dx, embedding_matrix, inputs)

    adam_update(embedding_matrix, dE, m['emb'], v['emb'], t, lr=lr)
    adam_update(W_out, dW_out, m['W_out'], v['W_out'], t, lr=lr)
    adam_update(b_out, db_out, m['b_out'], v['b_out'], t, lr=lr)
    for k in params:
        adam_update(params[k], block_grads[k], m[k], v[k], t, lr=lr)


    if step % 50 == 0 or step == steps - 1:
        print(f"step {step:3d} : loss: {loss:.6f}")




emb_out = embedding_matrix[inputs]
x = emb_out + pe
output, _ = decoder_block(x, params, num_heads)
logits = output @ W_out + b_out

predicted_ids = np.argmax(logits, axis=1)

predicted_symbols = [id_to_symbol[id] for id in predicted_ids]

target_symbols = [id_to_symbol[id] for id in targets]
input_symbols = [id_to_symbol[id] for id in inputs]


print("input symbols:", input_symbols)
print("target symbols:", target_symbols)
print("predicted symbols:", predicted_symbols)



plt.style.use('dark_background')

plt.figure(figsize=(8, 4))
plt.plot(losses, linewidth=2)
plt.title("Training Loss Curve")
plt.xlabel("Step")
plt.ylabel("Cross-Entropy Loss")
plt.grid(True, alpha=0.2)
plt.tight_layout()
plt.show()