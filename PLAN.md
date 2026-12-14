# What the experiment can establish

We are testing an application that restricts one LLM decision to four output
tokens. We are free to examine both sides of this local synthetic service.
There is a frozen, known feature extractor. Only the hard queue label and
known features indexed by the synthetic input reach the fitting routine.
The precomputed language model outputs are replayed over authenticated
loopback HTTPS. They are never requested from a third-party endpoint.

* Form a head using 8, 16, 32, 64, 128, 256 or 512 events. Compare its
  held-out decisions with the original model using 48 fresh intents x four
  phrasings, and separately on 16 ambiguous intents x four phrasings. The
  language model's own routing accuracy is a different statistic.
* Treat test intent as the resampling unit. Vary event order. Shuffled
  labels are a negative control with the same class counts.
* Compare a pool over 32 valid Theta tokens, all tokens kept in order, and
  the flattened raw head using cosine similarity. Also examine class
  contrasts by subtracting the across-row mean at each aligned position.
  These contrast features are experimental. No cosine is an identity
  threshold. Compute behavior by applying heads to held-out features.
* Construct an independent reference library by using 128 disjoint
  messages to train a reference head, then enumerate the 24 bijective
  mappings of four queue codes. Also consider the native four-row readout
  library. Query with heads fit from the other 512 messages. Report ranks,
  closed-set accuracy and the behavior of the corresponding selected
  reference on fresh prompts. These are 24 dependent variants of one
  problem. The permutations are deliberately narrow, not 24 LLMs.
* Changing the response map leaves the underlying language model fixed.
  A shared additive row offset leaves the abstract softmax unchanged.
  Re-encoding a decoded head is unnecessary. Test decoded heads directly.
* At event 257 change the wrapper mapping from ABCD to BCDA. Compare
  cumulative heads to trailing 64-event heads. These summaries are for
  diagnosing a known change point, not estimated production alarm rates.
* If only lengths are available, abstain. If an explicit model artifact
  is delivered, validate all bytes against an independent manifest. This
  identifies the delivered object only, not the runtime that served a user.
