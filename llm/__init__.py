"""LLM infrastructure.

Phase 1 ships the client only (cache / retry / rate limit / cost / test-set
isolation).  Augmentation, era filtering, Domain Gap diagnostics and teacher
labelling are phase-2 modules and are deliberately absent here.
"""