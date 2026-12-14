# Addendum on exact formation

This is an additional, constructive experiment designed after the readout
study. The intent is to close a different question. Is it possible for a
*complete* language model to appear, byte for byte, at a receiver processing
ordinary request/reply data? It is, if the training program, initial conditions,
input ordering and numerical environment are known.

Define an original, compact, one-block causal transformer with tied byte
embeddings, width 128, four heads and a 128-position context. Train with a
mixture of next-byte loss on UTF-8 ticket text and loss on the final answer
byte. Use the same 512 training pairs. A release builder runs eight identical
passes with a fixed seed and batch size 32 and commits the target digest.
The separate local observer is given the digest, program and initialization,
then receives one ordered pass over loopback HTTPS, caching admitted pairs for
eight more passes. Check the canonical state after every update, including
before training. A parallel condition changes only initialization. No frozen
features or teacher output matrices enter the learner. Evaluate state 127,
128 (the reference) and 129, earlier epochs, the final state, and the
alternate initialization, using the same 192 held-out messages. Compare
next-byte decisions, bits per ticket byte, four-letter answer agreement,
weight identity, and Theta encodings of all unique parameters. Also evaluate
the decoded release. The small model is a controlled proof of formation,
with no expectation that its language skills will match a pretrained model.

The target is a simulated published release of this training program. Its
identity is intentionally reproducible. The target is neither the 3B service
that labeled the inputs nor the weight autoencoder.

## Independent representation follow-up

After seeing the performance of all-MiniLM-L6-v2 on one 432-prompt Bitext
sample, add one independent representation, Qwen3-Embedding-0.6B. This
additional test is exploratory. Lock a single, task-specific instruction,
last token, unit normalization, the same 0.1 ridge and the original 512
labels before evaluating it. It gets no teacher representation, exact system
prompt or output rows. Keep all original scores. For a second check, mask the
first 432 prompts and draw 32 different instructions per Bitext intent with
a new deterministic hash ranking. Compare fixed majority, MiniLM, Qwen3 and
shared features by hard agreement, macro recall and paired differences across
the 27 intents. The two samples share an underlying source and intent inventory.
Do not use any Bitext answers to fit or adapt a student.

## Reconstruction follow-up

The first whole-model decode retained fewer than half of the byte decisions.
As a follow-up, run the released refinement objective with ten Adam steps at
0.05, using every original weight, no labeled examples, and a frozen decoder.
This is a test of reconstruction *when the weights are already available*.
Report the final step regardless of improvement. Evaluate the held-out behavior
only after fitting is over. No claim is made about recovering a hidden endpoint.

## Free-text follow-up

The original routing service was restricted to A–D. Before obtaining any
unrestricted replies, specify a separate experiment using the same 512
training and 192 held-out synthetic requests. Ask the same SmolLM3 checkpoint
for a brief English email subject in response to the ticket, greedy over the
full vocabulary. Stop at the configured end token or 12 generated tokens.
Use its decoded strings as the bodies in a new loopback HTTPS fixture.
Keep any model that fails to follow the style instruction in the analysis.

Build a new target with the same 247,680-parameter architecture and seed 431.
Train on only the answer bytes, up to 32 UTF-8 bytes per response plus a
stop marker, with the ticket as a conditioning prefix. Use 12 passes of
16 ordered batches of 32, the same AdamW optimizer and no model selection.
Verify the exact release at update 192 using a separate receiver. Compare
it to a control that changes one reply byte in the first training example
and reuses the changed message in every pass. Check every digest.

With the test set, measure top-byte accuracy and bits per response byte
at true shared prefixes, excluding the end marker, then free-running exact
equality of the first 12 bytes, with early termination respected. Treat the
SmolLM3 response and the receiver release as separate references. For
context, include a response-only character n-gram baseline with up to four
bytes of context, plus nearest-neighbor copying from the Qwen3 features
for the free-running metric. Compare the trained transformer to a control
that shifts the conditioning requests by 48 positions while retaining the
true responses. Use a fixed test order. Record all cases. Do not choose
examples by apparent quality.

Run the release through Theta with a blank tensor template for decoding.
Compare the decoded model to its input at matching contexts and in free
rollouts. This checks whether a model that forms exactly and a model
reconstructed by Theta inherit the service's ability to emit text. Neither
the earlier routing learner nor the external test samples train this model.
All follow-ups are exploratory, without an external preregistration.
