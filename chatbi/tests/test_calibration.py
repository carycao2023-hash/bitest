"""第二阶段：校准服务（可靠性图 + PAV + 漂移）。"""
from chatbi.calibration import CalibrationService, _pav


def test_pav_monotone_and_span():
    out = _pav([0.9, 0.7, 0.8, 1.0], [10, 10, 10, 10])
    assert len(out) == 4
    assert all(a <= b for a, b in zip(out, out[1:]))


def test_fit_produces_n_bins_monotone():
    cal = CalibrationService(n_bins=10)
    pairs = [(0.1, False), (0.2, False), (0.35, True), (0.45, False),
             (0.55, True), (0.65, True), (0.75, True), (0.85, True), (0.95, True)]
    cal.fit(pairs)
    assert len(cal.bin_correct) == 10
    assert all(a <= b for a, b in zip(cal.bin_correct, cal.bin_correct[1:]))
    assert cal.n_samples == len(pairs)


def test_calibrate_identity_when_unfitted():
    cal = CalibrationService()
    assert cal.calibrate(0.777) == 0.777


def test_drift_zero_when_perfect():
    cal = CalibrationService(n_bins=4)
    cal.fit([(0.9, True), (0.9, True), (0.1, False), (0.1, False)])
    assert cal.drift([(0.9, True), (0.9, True)]) == 0.0
