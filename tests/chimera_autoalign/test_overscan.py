# SPDX-FileCopyrightText: 2026-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import numpy as np
import pytest
from astropy.io import fits

from chimera_autoalign.util.overscan import OverscanCorr

# 8 serial ports x 2 parallel halves, split by parallel over-scan rows
SERIAL, PARALLEL = 8, 2
WIDTH, HEIGHT = 20, 30  # science pixels of one section
PRE, POS, PSCAN = 3, 3, 4
PORT = PRE + WIDTH + POS
NX, NY = SERIAL * PORT, PARALLEL * HEIGHT + 2 * PSCAN


def section_rows(p):
    return (0, HEIGHT) if p == 0 else (HEIGHT + 2 * PSCAN, NY)


def section_cols(s):
    return (s * PORT + PRE, s * PORT + PRE + WIDTH)


def bias(s, p):
    return 500.0 + 10 * s + p


def signal(s, p):
    return 1000.0 * (s + 1) + 100.0 * p


def write_config(path, correct):
    lines = [f"[ccdconfig]\nserialports: {SERIAL}\nparallelports: {PARALLEL}"]
    for s in range(SERIAL):
        for p in range(PARALLEL):
            r0, r1 = section_rows(p)
            c0, c1 = section_cols(s)
            lines.append(
                f"[section_{s + 1}_{p + 1}]\n"
                f"region: [{r0}:{r1},{c0}:{c1}]\n"
                f"serialprescan: {PRE}\nserialprescancorr: {correct}\n"
                f"serialposscan: {POS}\nserialposscancorr: {correct}\n"
                f"parallelprescan: {0 if p == 0 else PSCAN}\n"
                "parallelprescancorr: False\n"
                f"parallelposscan: {PSCAN if p == 0 else 0}\n"
                "parallelposscancorr: False"
            )
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.fixture
def frame(tmp_path):
    data = np.zeros((NY, NX), dtype=np.float32)
    for s in range(SERIAL):
        for p in range(PARALLEL):
            r0, r1 = section_rows(p)
            c0, c1 = section_cols(s)
            data[r0:r1, s * PORT : (s + 1) * PORT] = bias(s, p)
            data[r0:r1, c0:c1] += signal(s, p)
    # read noise: the scan levels are medians of a 2-sigma clip
    data += np.random.default_rng(5).normal(0.0, 2.0, data.shape).astype(np.float32)
    path = tmp_path / "frame.fits"
    fits.writeto(path, data)
    return str(path)


def blocks(data):
    for s in range(SERIAL):
        for p in range(PARALLEL):
            yield s, p, data[p * HEIGHT : (p + 1) * HEIGHT, s * WIDTH : (s + 1) * WIDTH]


def test_trim_keeps_the_science_sections(frame, tmp_path):
    corr = OverscanCorr()
    corr.read(frame)
    corr.load_configuration(write_config(tmp_path / "ccd.conf", False))

    assert len(corr._ccdsections) == SERIAL * PARALLEL
    trimmed = corr.trim()

    assert trimmed.data.shape == (PARALLEL * HEIGHT, SERIAL * WIDTH)
    for s, p, block in blocks(trimmed.data):
        np.testing.assert_allclose(block, bias(s, p) + signal(s, p), atol=15)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_overscan_subtracts_the_serial_scans(frame, tmp_path):
    corr = OverscanCorr()
    corr.read(frame)
    corr.load_configuration(write_config(tmp_path / "ccd.conf", True))

    corr.overscan()
    trimmed = corr.trim()

    for s, p, block in blocks(trimmed.data):
        np.testing.assert_allclose(block, signal(s, p), atol=15)
        assert abs(np.mean(block) - signal(s, p)) < 1.0
