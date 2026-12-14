# Phase 2 study plan

Written after inspecting public release metadata, tensor layouts and the original lab,
before measuring the new outcomes. This is a local study plan. There is no third-party
registration. Retain negative results, distinguish implementation corrections from
post-hoc work, and report how much of each transfer was actually used.

## A. Can ordinary first bytes predict an unfamiliar checkpoint's language loss?

Use 24 release steps at each of four Pythia sizes (14M, 31M, 70M, 160M).
[The pins](releases.json) specify the design. We replaced step 1 with step 3000
for every size when the release manifests showed that 14M steps 0 and 1 share
one file. Use each size's common tokenizer and configuration with the specified
weights. Do not use the step, release name, content hash or later bytes as
input to the learned estimators.

- Inputs are statistics of the first 16, 128 and 2048 rows of the first stored
  vocabulary matrix, in actual file order. Count all file bytes from offset zero.
  Primary budget is 128 rows. Compare a small tanh neural regressor, linear ridge,
  a constant training mean and a metadata-only baseline. Include a privileged
  baseline using the same step in the other sizes. A label permutation is a
  negative control.
- Ground truth is the total teacher-forced negative log probability in bits
  divided by total UTF-8 bytes, plus next-token accuracy as a secondary outcome.
  Use the 192 synthetic test requests from phase 1 as independent sequences with
  a fixed start token. The predictor estimates aggregate metrics on this same
  probe suite. The test unit is a checkpoint, not a ticket.
- In the primary split, hold out one entire size and one parity of the **index**
  in the sorted step grid. Exclude both from fitting. Repeat for four sizes
  and two parities. Score mean absolute error overall, by size and for
  steps >= 12,000. Separately test within-size interpolation with alternating steps.
  The checkpoints share four training trajectories, so do not treat them as
  96 independent models. Test transfer to three other releases in the pins
  without retuning. These use tied embeddings and different tokenizers.
- An operational early estimate should improve on a simple baseline in the regime
  it claims to cover. A useful signal on early training alone does not qualify a
  method to grade finished models.

## B. Can changing the transfer order make early execution useful?

A cooperating publisher can send a coarse description of **all** parameters
before transmitting precision refinements. Test this separately from A.

- Use the phase 1 SmolLM3-3B release. Group BF16 matrix entries in blocks of 64.
  Send block maxima, signs and the first magnitude bits, followed by refinements
  and an exact suffix. Use 4, 6 and 8 bits per matrix entry before overhead.
  Keep small one-dimensional parameters intact. Charge metadata and escapes.
  Compare against a direct high-byte approximation and a uniform groupwise
  low-bit approximation. Check reconstruction against the source bytes.
- Primary metric is top-choice agreement with the complete checkpoint on
  the 192 original routing tests at the 8-bit stage. Descriptive feasibility
  target is at least 95% agreement by 60% of the original tensor payload.
  This tests a four-choice decision, not general safety. Report all budgets.
  Also compare unrestricted next-token decisions, loss, and greedy generation
  on fixed inputs. Test portability on other BF16 models. Keep any deployment
  recommendation separate from a target on one experiment.
- Use an actual loopback HTTPS replay with prefix-only input, no suffix until
  the first result, complete verification at the end and corruption controls.
  Measure processing time. Distinguish elapsed time in a staged transfer from
  the deadline in a continuously flowing transfer. Report the link rate at
  which compute becomes the bottleneck. Compare the progressive stream to
  its own length as well as the uncompressed file.
- Include a pair of valid models with identical observed prefixes but different
  decisions. Explore whether a restricted decision can be certified from
  bounds on missing weights. A successful preview is never a release
  integrity check or a general deployment approval.
