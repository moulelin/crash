"""Fixed shared-code scale experiment.

The package deliberately keeps pool construction, prompt materialization,
model execution, and analysis in separate stages.  In particular, model-facing
stages consume only pre-tokenized ``problem + code`` prompts; provenance such
as the generator model is never formatted into a prompt.
"""

