# Auxiliary study C · Theta-3B on unmodified file prefixes

An exploratory extension of A, specified after collection began and before
training or scoring the panel regressors. The two primary experiments stand
independently of this added comparison.

Can a pretrained neural representation of weights improve the predictions?
Use a separate range response for just the 128-row prefix, requiring its digest
to agree with the measurement of the pinned full file. This protects the
study from mismatched bytes. Never pass a digest into a regressor. All prefixes
undergo the same deterministic crop of the first 128 columns of each of the
128 rows. It keeps matrix geometry fixed and never pads a smaller model.
It also discards potentially useful coordinates from the wider models.

* Encode this isolated 128 × 128 matrix with the released, frozen Theta-3B
  encoder on CPU in FP32. Use a single bias-free linear module, a zero vector
  for layer-name conditioning and a zero description. This deliberately
  ablates model identity signals and avoids pretending this crop is a stored
  complete layer. Use the public pipeline's windowing, one matrix per forward
  pass. Check all input scalars and retain valid latent tokens only.
* Pool the coordinate means and population standard deviations across those
  tokens. Compare the same statistical features as A on the same crop, plus
  a combined input with both representations. Use each of A's held-out folds,
  models, controls and metrics unchanged. Report results, even if Theta loses.
* Record measured encoding costs. A predictive association would be useful
  only if its accuracy and latency justified it. No claim about Theta on
  complete models, other pooling schemes or other conditioning follows.
