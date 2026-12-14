# What the experiment can establish

The [download proofs and counterexample](progressive/WIRE.md) cover a separate question about receiving model files. This page covers model formation from events.

We use **formation** to mean that a declared computation at a receiver
reaches a specified inference state at an observation boundary. A
**behavior** is a measurable output under stated inputs, modes and decoding
rules. A positive result has to specify both the object and the boundary.

| Claim | Suitable evidence | What remains open |
|---|---|---|
| A release arrived intact | Complete length and digest under a trusted manifest, parsed tensor checks | Which process used it |
| A local state formed | Compare every canonical byte, or its trusted full digest, at each checked step | Other states between checks, the sender's state, training history |
| A stored candidate is close | A named distance with aligned tensors and a recorded encoder | Identity, reliability on new requests |
| Specific replies agree | Execute both systems on the same probes with fixed conditions | All untested inputs or conditions |
| A formula holds generally | A mathematical argument with assumptions | Rounding and implementation mistakes |

All four checks run offline. The first needs only Python. The remaining
three also need NumPy. Run them together with `make proofs`.

| Command | Evidence |
|---|---|
| `python -I proofs/exact.py` | Rational arithmetic and exhaustive finite examples. |
| `python proofs/subspace.py` | Integer rank certificate and all 704 pairs of alternative decisions. |
| `python proofs/verify.py` | Independent checks of the arrays, fingerprints and numerical claims. |
| `python proofs/forward.py` | Causal attention and greedy generation in FP64 from the two verified receiver snapshots. |

See the [reproduction guide](REPRODUCE.md) to generate new observations.
The checksum list detects changes when trusted. The evidence and list
are distributed together, so they cannot authenticate their own publisher.

## 1. Why a receiver can form an exact target

Let $S_t$ contain **all** state needed to compute the next training step.
This includes optimizer buffers, sequence counters, random generator state,
batch order and the implementation's numerical conventions. Fix a
deterministic transition $F$, admitted inputs $e_1,\ldots,e_T$ and an
initial state $S_0$. Define $S_t=F(S_{t-1},e_t)$.

**Proposition.** A second execution with the same initial state, inputs
and transition produces the same state at every step.

**Proof.** Equality at step zero is an assumption. Given equality at
$t-1$, applying the same function to the same two arguments gives equality
at $t$. Induction covers every step through $T$. Projection onto the
inference tensors preserves equality. The converse need not hold. Two
different histories can give equal inference tensors. $\square$

This proves *constructibility* under a recipe. The 512 approved replies
are one ingredient. They do not encode the initializer, optimizer,
architecture, batch schedule, prompt, label semantics or runtime.
A random seed alone does not fix every kernel across platforms.

For a target byte string $b$ and canonical serialization $C$, the exact
hit set is $\{t:C(S_t)=b\}$. Checking step zero and every subsequent
admitted update finds all such hits over that finite sequence by
enumeration. An evaluated SHA-256 equality substitutes for byte equality
under a collision or second-preimage assumption. Where two complete
states are available, direct byte comparison removes that assumption.
A failed comparison excludes that specified representation at that step
only. An untrusted program could fabricate a matching log.

- The package's `.twhead` record binds the feature-space ID, ordered class
  names, dimension, regularization, numerical specification and little-endian
  FP32 matrix. An ID names a feature map. It cannot prove the caller
  actually computed that map.
- The four-row study digest uses a different domain prefix and a fixed
  tensor convention. [The bridge](scripts/bridge.py) reports both hashes.
- The local byte model hashes the program tag, sorted tensor names, ranks,
  shapes and all FP32 values. The 16 tensors account for 247,680 unique
  parameters with tied input and output embeddings. The program and its
  configuration must be fixed independently. A checkpoint for inference
  omits the optimizer and random generator.
- The transport experiment also hashes serialized files. Two approved
  packages in [the transfer log](results/transfer.json) have different
  file bytes and the same tensor fingerprint. A release receipt does not
  attest to the identity of a remote inference endpoint.

## 2. A unique solution to the chosen learning problem

Use $n$ normalized nonzero feature vectors as rows of $X\in\mathbb R^{n\times d}$.
The row of $Y\in\mathbb R^{n\times K}$ for class $j$ is
$(e_j-\mathbf{1}/K)^T$. The package fits a no-bias readout
$W\in\mathbb R^{K\times d}$ with penalty $\lambda>0$.

$$
L(W)=\lVert XW^T-Y\rVert_F^2+\lambda\lVert W\rVert_F^2 .
$$

**Proposition.** The unique minimizer satisfies
$WA=B$, where $A=X^TX+\lambda I_d$ and $B=Y^TX$.

**Proof.** Differentiating gives $\nabla L=2(WA-B)$. For every
nonzero $v$, $v^TAv=\lVert Xv\rVert^2+\lambda\lVert v\rVert^2>0$.
Thus $A$ is positive definite. The loss is strictly convex in each
independent row. Its unique stationary point is the minimizer $BA^{-1}$.
The identity $(XX^T+\lambda I_n)X=XA$ gives the dual form
$W=Y^T(XX^T+\lambda I_n)^{-1}X$. $\square$

**Proposition.** The incremental receiver computes that solution for
every prefix in exact arithmetic.

**Proof.** Initialize $P=I_d/\lambda$ and $W=0$. For the next column
vectors $x,y$, the sufficient statistics change to $A'=A+xx^T$ and
$B'=B+yx^T$. Write $q=Px$ and $g=q/(1+x^Tq)$. The denominator is
positive since $P=A^{-1}$ is positive definite. Then

$$
P'=P-gq^T,\qquad W'=W+(y-Wx)g^T .
$$

Multiplying $P'$ by $A'$ gives the identity because $q^TA=x^T$
and $g(1+q^Tx)=q$. Likewise $g^TA'=x^T$, so
$W'A'=WA+Wxx^T+(y-Wx)x^T=B'$. Both invariants hold initially and
propagate. $\square$

Uniqueness here is relative to the features, targets and strictly convex
loss we chose. Another classifier can produce the observed answers.
Numerical code uses FP64 training arithmetic and FP32 snapshots. Very small
penalties and nearly dependent features can magnify floating-point error.
The [NumPy](results/bridge-numpy.json) and [Inductor](results/bridge-inductor.json)
runs check seven actual prefix matrices. Their measured bit equality does
not follow from the real-arithmetic theorem.

### A complete hand calculation

Use [these three events](examples/three-events/events.jsonl), in order. The
features are $(1,0),(0,1),(1,0)$, the classes are `assist`, `dispatch`,
`assist` and $\lambda=1$. At the second event $X=I_2$ and $A=2I_2$.

$$
W_2=\begin{pmatrix}1/4&-1/4\\-1/4&1/4\end{pmatrix},\qquad
W_3=\begin{pmatrix}1/3&-1/4\\-1/3&1/4\end{pmatrix}.
$$

The chosen target is $W_2$. Neither the zero matrix nor the first update
has its nonzero second column. The third update changes the first column.
The single exact hit is therefore at event 2. For the probe
$x=(4,5)^T/\sqrt{41}$, multiply both score vectors by the positive
$\sqrt{41}$ to see the change directly.

| State | assist | dispatch | Top choice |
|---|---:|---:|---|
| $W_2$ | $-1/4$ | $1/4$ | dispatch |
| $W_3$ | $1/12$ | $-1/12$ | assist |

The [target record](examples/three-events/target.json) contains the matrix
and SHA-256. The independent checker derives both. The two matrices have
cosine $7/\sqrt{50}\approx0.989949$ despite this change in decision.

### How surprising is a hit?

A digest detects a state. Its length does not tell us how often a learning
rule reaches the state by chance. Fix the target and the three inputs above.
Replace each label by an independent fair draw. Only `assist` followed by
`dispatch` gives the target at step 2. Either third label works because
we score **any** hit. No sequence can produce the target at step 3. Its
top-left entry is then one of $-1/3, 0, 1/3$. The exact hit probability is
therefore $2/8=1/4$. The checker enumerates all eight sequences and
compares the canonical model bytes, without assuming anything about SHA-256.

More generally, choose a null distribution for admitted events, fix a
set of $M$ target byte strings in advance, and specify $T$ observation
times. If each particular target has probability at most $p_t$ of being
the computed state at time $t$, the union bound gives

$$
\Pr(\text{at least one hit})\le\min\left(1,M\sum_{t=1}^T p_t\right).
$$

The sum follows by counting indicators over times and targets. It requires
no independence. A deterministic initial state can already give $p_1=1$.
The bound is useful only with a justified null model. An example with
independent uniform bytes gives a fixed $L$-byte pattern probability
$256^{-L}$ at one offset. Learned weights, network protocols and fitted
states do not generally satisfy that model. Searching many offsets,
feature extractors, initializations, checkpoints or similarity thresholds
and reporting only the closest result changes the experiment. Neither
the successful reruns nor two failed controls estimate a false-positive
rate on arbitrary Internet traffic.

## 3. Why ordinary replies cannot determine arbitrary hidden weights

**Counting bound.** Fix requests, order, response format and all other
side information in advance. If only a symbol from $K$ choices is revealed
on each of $n$ steps, there are at most $K^n$ distinct transcripts. Even
an adaptive deterministic requester has at most that many terminal paths
at fixed depth. If more than $K^n$ possible deterministic services are
under consideration, at least two map to the same transcript. An algorithm
using only the transcript must give the same answer on both and cannot
identify both correctly. Here $4^{512}=2^{1024}$. This bound concerns the
reply symbols. Shared hidden vectors, checkpoint files, timing and auxiliary
metadata change the information available.

**Identical probabilities with different parameters.** Let
$V=W+\mathbf{1}a^T$ with $a\ne0$. Then
$Vx=Wx+(a^Tx)\mathbf{1}$. Every pairwise difference is unchanged.
The common positive multiplier in the softmax numerator and denominator
cancels. Even observing the entire class distribution for every input
cannot distinguish these two unconstrained matrices. Centering the rows
chooses a representative of this symmetry.

**Different behavior away from the observations.** If the observed
features do not span the input space, take $v\ne0$ orthogonal to all of
them. The matrices $W$ and $W+uv^T$ yield identical scores on the observed
inputs. At $x=v$, their difference is $u\lVert v\rVert^2$ and can favor
any chosen class. In two dimensions the two matrices

$$
\begin{pmatrix}1&-1\\0&1\end{pmatrix},\qquad
\begin{pmatrix}1&1\\0&-1\end{pmatrix}
$$

agree on $(1,0)^T$ and choose opposite classes on $(0,1)^T$.

**Internal symmetry.** For a coordinatewise activation $\phi$ and a
permutation matrix $R$, $\phi(Rz)=R\phi(z)$. In an MLP,
$U\phi(Vx+b)$ equals $(UR^T)\phi(RVx+Rb)$. Hidden-unit names can therefore
change along with the weights while the real-valued function stays the
same. The complete-model permutation control also measures rounding error.

**Length-only observation.** The two application traces in
[data/transport.json](data/transport.json) share all recorded request and
response length pairs. The fixed rotation changes each original answer.
Every deterministic rule seeing those length pairs receives identical
inputs in both worlds, so it cannot recover both correct answer streams.
No stronger statement about all network metadata follows. In particular,
packet timing and packetization were not equated.

### An exact obstruction on the measured SmolLM3 features

**Data and scope.** Let $X$ be the 512 training rows, $Z$ the 192 test
rows, and $U$ the four native A–D output rows. Each row has 2,048 columns.
Start with the actual stored binary values in
[the features](data/features.npz) and [the readout](data/teacher.npz).
Training normalizes nonzero features by positive scalars, which preserves
row span. The claims below concern the registered four-code decision
problem. They make no assumption about unobserved Internet traffic.

**Claim 1.** No choice of labels or ridge penalty in this exact-arithmetic
learner can reproduce the four native rows, even up to a common row shift
and nonzero overall scale. This holds for every subset, ordering and
repetition of the training inputs with the original zero initialization.

**Certificate.** Stack these rows in this order, retaining the order of
`data/messages.jsonl` within each split. The middle three rows are score
contrasts against the fourth class.

$$
A=\begin{bmatrix}
X \\ U_A-U_D \\ U_B-U_D \\ U_C-U_D \\ Z
\end{bmatrix}.
$$

Take the first 707 columns. Multiply every entry by $2^{25}$. The supplied
floats are dyadic and the checker verifies **every scaled value is an
integer**. Use the differences of scaled integers for the three contrasts.
For this square integer matrix $B$, elimination gives

$$
\det B \equiv 60153 \pmod{65521}.
$$

The checker verifies primality by trial division and accounts for row swaps.
All products of reduced residues are below $2^{32}$ and fit in signed 64-bit
storage. The nonzero residue implies a nonzero integer determinant. A zero
integer determinant would be zero modulo any prime. Therefore the 707 rows
are independent over the reals. This is an exact certificate for these values,
with no singular-value tolerance.

**Proof of Claim 1.** The dual solution in section 2 expresses each learned
row as a linear combination of training features. Every pairwise row
difference is in the same span. None of the three certified native
contrasts belongs to it. A common shift cancels in the differences and a
nonzero scale cannot move them into the span. This proves the obstruction.
It also rules out equality of the four-way softmax distributions for
**every** real feature vector, since equality would force identical pairwise
log-odds. It does not rule out many equal top choices. Rounding can move a
computed row outside this exact subspace. The implementation therefore
checks actual FP32 states separately.

For scale, let $C=U-\mathbf 1\bar U$ subtract the mean row and let $P$
orthogonally project onto the training span. A numerical QR calculation
gives $\lVert C-CP\rVert_F/\lVert C\rVert_F=0.760547$. For any nonzero
matrix $V$ of rows in the span, $\langle V,C\rangle=\langle V,CP\rangle$.
Cauchy–Schwarz bounds its cosine with $C$ by
$\lVert CP\rVert_F/\lVert C\rVert_F\approx0.649282$. The diagnostic $CP$
still matches 191/192 service decisions. Computing it uses the known
native rows, so it is an oracle comparison. Learning from hard replies
and shared features produced 182/192.

**Claim 2.** Even exact, unrounded training logits on these 512 inputs
leave the logits on all 192 reserved test inputs unconstrained within
the larger family of arbitrary linear readouts.

**Proof.** The 704 rows of $G=[X;Z]$ form a subset of the independent
rows above. Consequently $GG^T$ is invertible. For any prescribed real
test scores $L$, stack the desired scores $H=[XU^T;L]$. Then

$$
V^T=U^T+G^T(GG^T)^{-1}(H-GU^T)
\quad\Longrightarrow\quad
GV^T=H.
$$

This is a post-hoc existence proof with access to all the feature rows.
It does not say the registered ridge learner can find such a $V$.
It does not require an arbitrary hidden model to be linear either. Two
systems can share the entire frozen feature extractor and differ in
their last four-way decision layer.

**Finite witness.** We used a least-squares solver for the correction
above, choosing $L$ by cycling the native scores one position. The
[single FP32 matrix](results/subspace.npz) was rounded once. The checker
scales the features by $2^{25}$ and the weights by $2^{39}$ and uses Python
integers for every dot product. With a shared denominator of $2^{64}$,
it proves all maxima are unique, all 512 training choices agree, and
all 192 test choices change. The maximum absolute training logit error is
below $5.7\times10^{-7}$ after rounding. Exact logit equality in the real
construction and equality of decisions in the finite witness are distinct
claims. This counterexample deliberately uses the test inputs and native
rows. It is excluded from training, catalog selection and performance
comparisons.

Run `python proofs/subspace.py` to check the released
[certificate](results/subspace.json) and matrix. Use
`python proofs/subspace.py --write-to runs/new-witness` to construct a
new matrix from the data. The real solution is evaluated with a numerical
solver, so reconstructed FP32 bytes can vary across linear algebra libraries.

### What cooperation changes

There is no contradiction between ambiguity of a hidden model and
uniqueness of the chosen local readout. On these 512 independent inputs
the matrix $M=(XX^T+\lambda I)^{-1}X$ has full row rank. If two training
label matrices produce one exact ridge target, then
$(Y_1-Y_2)^T M=0$. Multiplying by a right inverse of $M$ proves
$Y_1=Y_2$. For a specified final readout formed by this recipe and
independent uniform labels, the chance of the **same mathematical matrix**
at that fixed endpoint is $4^{-512}$. The conditions matter. This calculation
does not cover arbitrary streams, FP32 rounding, digest equality, or a
search over multiple targets and times. In fact $4^{512}$ distinct matrices
cannot all have distinct 256-bit digests.

Now suppose the operator intentionally supplies the same hidden features
and all four native scores for each training input. Subtract the mean
of each score vector, preserving every decision. Call the resulting
512 × 4 matrix $S$. For this experiment $X$ contains the **raw** features.
The unique minimum-Frobenius-norm interpolant satisfies

$$
W_{\min}^T = X^T (XX^T)^{-1} S .
$$

**Proof.** Full row rank gives $XW_{\min}^T=S$. Every other solution
adds a matrix with columns in the null space of $X$. Those columns
are perpendicular to the columns of $W_{\min}^T$, so a nonzero addition
strictly increases squared norm. With exact unrounded native scores,
$W_{\min}$ is precisely the projection of the centered native readout
onto the training span. Recorded scores are rounded by CPU inference.

A streaming solution at each step keeps an orthonormal basis of previous
feature rows. Let $q$ be the normalized residual of the new feature $x$
against that span, and let $s$ be its centered score vector. Then

$$
W' = W + (s-Wx)q^T/(q^T x).
$$

Here $q^Tx$ is the positive residual norm. Orthogonality preserves every
previous prediction and substitution gives $W'x=s$. Every row of
$W'$ is in the enlarged span, establishing minimal norm by the argument
above. This procedure is only defined for independent rows as implemented.

The [cooperative replay](src/cooperative.py) publishes the target using
a batch least-squares solve and computes the stream with two passes of
orthogonalization at every step. A third solve in `proofs/verify.py`
uses QR. The score-based stream matched the full reference bytes at event
512 and predicted 191/192 held-out answers. The winner-only control with
the same update rule got 170/192. Doubling all centered scores gave a
different readout with the same decisions. These are controlled observations
with privileged signals. The separately fitted regularized classifier
in section 2 uses a different objective.

## 4. What a descriptor can and cannot tell us

Let $Z$ be an ordered sequence of $m$ encoded tokens and
$\mu(Z)=m^{-1}\mathbf{1}^TZ$. A permutation matrix $P$ satisfies
$\mathbf{1}^TP=\mathbf{1}^T$, so $\mu(PZ)=\mu(Z)$. Mean pooling
necessarily loses order. This identity concerns **already encoded tokens**.
It does not assume that Theta's attention or positional conditioning
commutes with a permutation of input rows.

Now permute the output rows of a classifier by a four-cycle. Wherever
the top logit is unique, the winning code moves with the row. A
four-cycle leaves no code fixed, so the old and new decision differ at
every such input. This transformation also gives the exact ridge solution
for correspondingly permuted training labels by linearity of $B$ in $Y$.
In the supplied experiment, the pooled cosine of the two learned heads
is approximately 0.987938 and they agree on zero of 192 decisions.
This refutes a high-similarity shortcut for these measurements. It supplies
no universal acceptance threshold.

A stronger obstruction holds for a fixed probe. Take rows $(1,\epsilon)$
and $(1,-\epsilon)$ and swap them. On $(0,1)^T$ the winner always changes
for $\epsilon>0$. Matrix cosine tends to one as $\epsilon$ goes to zero.
The same limit holds for any descriptor continuous at the common limiting
matrix with a nonzero value there. This last statement is conditional on
continuity and a nonzero limit.

## 5. A sufficient behavioral guarantee at a fixed input

Let $s$ and $t$ be two score vectors for the same input. If $i$ wins in
$s$ with margin $m=s_i-\max_{j\ne i}s_j$, set
$\delta=\max_j|t_j-s_j|$. For all competitors $j$,

$$
t_i-t_j\ \ge\ s_i-s_j-2\delta\ \ge\ m-2\delta .
$$

Thus $m>2\delta$ guarantees the same unique winner. Equality at the
boundary can produce a tie. Failing the check is inconclusive. For linear
heads and a unit probe, $\delta\le\max_i\lVert V_i-W_i\rVert_2$ by
Cauchy–Schwarz. The package's `compare` command checks the first, tighter
criterion using exact rational differences of the **computed binary64
scores**. Reported decimal gaps are rounded for display. Ties use the
first class in schema order.

For a greedy generator, equal first-prefix scores need not imply equal
continuations. If the start, tokenizer, stopping rule and state update
conventions are fixed, equal selected tokens along a shared prefix allow
the next prefix to stay shared by induction. A first divergent token
breaks this argument. This motivates testing both teacher-forced next
bytes and independent continuations in [the text experiment](METHODS.md).

## 6. Closed families and change alarms

**Finite compatible set.** Assume the only possible change is a bijection
on four codes, with noiseless paired old and new replies to the same
requests. If the observations define an injective partial map on $k$
distinct old codes, every bijection completing it corresponds to a
permutation of the remaining $4-k$ codes. Exactly $(4-k)!$ possibilities
survive. Contradictory or non-injective observations leave zero. Three
distinct consistent codes suffice for uniqueness inside this family.
Later contradictions can still disprove the family. A nearest candidate
without an abstention mechanism has no such guarantee.

**Conditional false-alarm bound.** Let $M_t$ equal one on a mistake by
a fixed predictor before the response. Suppose at every step the
conditional probability $p$ of a mistake given the allowed information
is at most $p_0$, where $0<p_0<p_1<1$. The multiplicative factor is
$p_1/p_0$ on mistakes and $(1-p_1)/(1-p_0)$ otherwise. Its conditional
expectation is

$$
p\frac{p_1}{p_0}+(1-p)\frac{1-p_1}{1-p_0}\ \le\ 1,
$$

because it increases in $p$ and equals one at $p_0$. A product started at
any fixed time is a nonnegative supermartingale initially equal to one.
A fixed convex mixture over start times retains this property. Components
that bet only on a predicted queue also require the conditional bound given
that prediction. The implementation gives half the weight to the aggregate
and one eighth to each of four queues. Stopping at the first crossing of
$1/\alpha$ or at the finite horizon bounds the expected stopped value by
one. Nonnegativity implies crossing probability at most $\alpha$.

The experiment uses $(p_0,p_1,\alpha)=(0.25,0.75,0.01)$ over 512 messages.
Observed accuracy on a finite sample does **not** establish that conditional
assumption. Treat the replay as a diagnostic and investigate an alert
before making any attribution.

## Evidence trail

- [Exact arithmetic](proofs/exact.py), [numerical audit](proofs/verify.py) and [independent forward pass](proofs/forward.py)
- [Compare a new run with the release](REPRODUCE.md#compare-a-new-run-with-the-release)
- [Full training recipe](METHODS.md) and [experiment plans](PLAN.md)
- [Primary sources](SOURCES.md), [file map](FILES.md) and [license notices](NOTICE.md)
