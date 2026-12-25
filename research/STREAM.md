# Causal PHASE dynamics

The implementation lives in [stream.py](../src/phase_nn/stream.py), [phase.py](../src/phase_nn/phase.py) and [language.py](../src/phase_nn/language.py). The names of the phases describe computational roles. We do not assume physical conservation or interpret the learned gates as thermodynamic quantities.

## One integration step

Let $x_t$ be the incoming residual at sequence position $t$, $h_t=\mathrm{LayerNorm}(x_t)$, $d$ the width and $r$ the slot count. One linear projection produces $v_t,f_t,c_t\in\mathbb R^d$, an address logit vector $z_t\in\mathbb R^r$ and one or two scalar logits $w_t,u_t$. The controller produces $\alpha_t=\mathrm{softmax}(W_ch_t+b_c)$ in SOLID, LIQUID, GAS, PLASMA order. It reads a different contextual state at each integration step and layer.

### SOLID stores continuations

Set $a_t=\mathrm{softmax}(\beta z_t)$, $\beta=4$ by default, $a_0=0$ and $b_t=\sigma(w_t)$. A write associates the previous address with the current value and address.

$$
m_t=[v_t,a_t,1],\quad M_t=M_{t-1}+b_t a_{t-1}m_t^\top,\qquad M_0=0.
$$

For a query $q$, let $R_t(q)$ return all but the last component of $q^\top M_t$, divided by its last component floored at $10^{-4}$. The final column tracks mass. Let $[y_t,p_t]=R_t(a_t)$. Then

$$
S_t=(1-\sigma(u_t))y_t+\sigma(u_t)R_t(p_t\odot p_t)_{1:d}.
$$

The second lookup follows an association within the **same prefix**. Squaring favors concentrated successor codes. With one read, omit the address from $m_t$, drop $u_t$ and use $S_t=y_t$. All query and write weights are nonnegative. Each normalized read is a convex combination of earlier or current values and zero, so its component magnitudes are bounded by the largest corresponding input magnitude. This bound does not extend to an entire residual network. Accumulated mass grows and repeated or colliding keys blend. There is no exact overwrite or indefinite recall guarantee.

Two optional interventions are independent.

- `adaptive_reads=True` clips $2\sigma(u_t)-0.5$ to $[0,1]$ and gathers only rows with a positive coefficient for the second contraction. Inactive rows have zero gate gradient. Dynamic indexing can synchronize devices and the direct scan has higher activation cost.
- `suppress_repeats=True` multiplies $b_t$ by $\min(1,4\lVert a_t-a_{t-1}\rVert_1)$. It stops identical consecutive addresses from accumulating mass. This can also suppress useful self-transitions. Increasing `address_scale` sharpens the slots but can increase collisions and reduce gradients. Change either setting only at a state reset.

### LIQUID transports recent context

With $g_t=\sigma(f_t)$ set $L_t=(1-g_t)\odot v_{t-1}+g_t\odot v_t$. The optional gated transport experiment uses $2g_t\odot v_{t-1}$. The latter relies on the residual to carry the current input. Missing history starts at zero.

### GAS disperses signals

Split projected channels into three nearly equal groups and read them from lags 2, 4 and 8. This fixed sparse stencil moves each channel along one edge. The next output projection mixes scales. With training temperature $\tau>0$, add independent noise $\sqrt{2\tau}\epsilon$, $\epsilon\sim\mathcal N(0,I)$, before mixing phases. Noise is off for all reported quality experiments.

### PLASMA coordinates the prefix

For positive channel charges $s_t=\sigma(c_t)$, the running field is

$$
P_t=\frac{\sum_{j\le t}s_j\odot v_j}{\max(10^{-4},\sum_{j\le t}s_j)}.
$$

All operations here are componentwise. The field can carry information across a long gap, but an average cannot identify every contributor. The numerator and mass of both prefix operators accumulate in at least FP32.

### Integration and masking

With $K$ shared-parameter integration steps, each step adds

$$
\frac1K\,\mathrm{Dropout}\left(W_o(\alpha_{t,S}S_t+\alpha_{t,L}L_t+
\alpha_{t,G}G_t+\alpha_{t,P}P_t)\right)
$$

to $x_t$. A pre-normalized residual GELU feed-forward network follows the last step. Each layer and step has separate temporal state. No absolute position table is needed. A masked block position advances the lag history with zero, breaks immediate adjacency and contributes no address, write or charge. Its output is zero. Masks do not clear older global state. Start a new state at document or user boundaries.

The four-way mixture uses shared projections. Disabling a phase sets its controller logit to negative infinity and renormalizes the rest. The uniform control ignores logits. Hard routing uses a one-hot forward choice and a softmax straight-through gradient. These controls still compute all phase candidates. Sparse work comes from the lag stencil and the optional conditional second read.

## Prefix factorization and cost

Let $D=d+r+1$ for two reads or $d+1$ for one. The direct recurrence stores a bank of $rD$ entries. For training and prefill we factor the recurrence into fixed tiles of $C=16$ positions. In a tile, stack writes as rows of $K_b$ and contents as rows of $V_b$. Sum $K_b^\top V_b$ across **earlier** tiles to get the entering bank $H_b$. For either query matrix $Q_b$ the unnormalized read equals

$$
Q_b H_b + \mathrm{tril}(Q_b K_b^\top)V_b.
$$

This follows by distributing the query across the sum of outer products and keeping only writes at or before each row. Zero padding at the right contributes no writes. The largest local score matrix is $16\times16$ per tile and there are $\lceil T/16\rceil$ tiles. The first read, its normalization and the second query are all causal, so induction over steps and layers preserves causality. Floating-point reduction order differs across partitions.

For fixed widths and depth, both training work and saved activations grow linearly in sequence length $T$. Per example and step the mixer costs $O(T[d^2+dr+rD+C(r+D)])$. The batched tiled path uses $O(T(d+r+D+C)+\lceil T/C\rceil rD)$ intermediate elements up to constant factors. The direct path, used for short chunks and conditional reads, can need $O(TrD)$ during training. FFN and vocabulary projections add their usual linear-in-length costs. Larger slot counts cost quadratically in $r$ for two reads.

In inference mode, each layer and step retains exactly $8d+r+rD+2d$ scalars per batch row. A token update consumes fixed work with respect to the preceding length. Returning generated tokens still takes linear output storage. Autograd through a stream retains graphs unless explicitly disabled or truncated.

## Prior work and boundaries

SOLID is related to recurrent kernel attention and additive fast weights. The shifted write, second address read and joint phase mixture are the particular hypotheses tested here. A claim of independent invention of linear attention or global architectural novelty would be unwarranted. See [Katharopoulos et al.](https://arxiv.org/abs/2006.16236) and [Schlag et al.](https://arxiv.org/abs/2102.11174).

The tiled computation shares the motivation of hardware-efficient [gated linear attention](https://arxiv.org/abs/2312.06635). [Mamba](https://arxiv.org/abs/2312.00752) and [Gated DeltaNet](https://arxiv.org/abs/2412.06464) motivate scrutiny of selective propagation, forgetting and interference. The local experiments do not benchmark those implementations or establish parity with them.
