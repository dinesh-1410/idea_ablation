"""Smoke test for the safety shield.

This script will exercise the safety shield with deliberately unsafe
controller commands (e.g. excessive bolus, dosing while hypoglycemic)
and verify that the shield clamps / suspends correctly without
breaking the environment loop.
"""
