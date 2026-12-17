"""Real-corpus harness.

Everything under here runs against a real cloned repository rather than the
synthetic inline inputs the rest of the suite uses. Gated on the
``LOREKEEPER_CORPUS_DIR`` env var so a bare ``pytest`` stays hermetic.
"""
