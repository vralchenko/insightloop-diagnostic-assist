"""Diagnostic Assist: turns a free-text service case into probable root causes.

The package implements the riskiest part of the design: going from similar
historical cases (which have no cause labels) to honest probabilities and a
useful next question. See docs/design_note.md for the full pipeline.
"""
