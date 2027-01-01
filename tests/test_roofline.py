"""Hardware profile lookup."""

import pytest

from memflow.profiling.roofline import HARDWARE, detect_profile


def test_detect_rtx_4060_laptop():
    prof = detect_profile("NVIDIA GeForce RTX 4060 Laptop GPU")
    assert prof.name == "RTX4060"
    assert prof.hbm_tb_s == 0.256
    assert prof.tflops == 23.22
    assert prof.hbm_gb == 8


def test_detect_known_profiles():
    assert detect_profile("NVIDIA A100-SXM4-80GB").name == "A100"
    assert detect_profile("NVIDIA GeForce RTX 4090").name == "RTX4090"


def test_unknown_device_does_not_fall_back_to_a100():
    with pytest.raises(KeyError):
        detect_profile("NVIDIA Mystery GPU")
    assert "RTX4060" in HARDWARE
