"""Continuous glucose monitor (CGM) noise model.

This module will implement a realistic CGM measurement model on top of the
true plasma glucose trajectory: sampling at a fixed sensor period,
sensor lag/delay, calibration bias, and correlated (e.g. AR) measurement
noise. The output is the noisy CGM signal seen by the controller.
"""
