"""Checks for the SQ4 protocol rerun (wf4_baseline_q4/sq4_protocol.py).

The ablations only change rule weights. Rule creation and merging depend on centres and global statistics,
never on w, so FULL, SHUFFLED_W and NO_W build the same rules from the same stream. That makes it possible
to check each rule's weights against FULL's, rule by rule.

    python -m pytest tests/test_sq4_protocol.py -q
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "wf4_baseline_q4"))
import sq4_protocol as sq4
from relevance.streams import build_stream

CFG = json.loads((ROOT / "configs" / "protocol" / "s1_gauss_abrupt.json").read_text())
SHORT = dict(CFG["stream"], n=3000, drift_at=1500)
PARAMS = CFG["variants"]["open"]
_cache = {}


def run(mode, seed=0):
    if (mode, seed) not in _cache:
        _cache[(mode, seed)] = sq4.run_stream(SHORT, PARAMS, seed, mode)
    return _cache[(mode, seed)]


def test_full_is_the_untouched_model():
    from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
    st = build_stream(SHORT, 0)
    m = EvolvingNeuroFuzzyUnimSafe(n_features=st.X.shape[1], n_classes=2, **PARAMS)
    correct = np.zeros(len(st.y))
    for t in range(len(st.y)):
        y_hat = 0 if t == 0 else int(m.predict(st.X[t:t + 1])[0])
        correct[t] = y_hat == st.y[t]
        m.partial_fit(st.X[t:t + 1], st.y[t:t + 1])
    c_full, m_full, _, _ = run("FULL")
    assert np.array_equal(correct, c_full)
    assert all(np.array_equal(a.w, b.w) for a, b in zip(m.rules, m_full.rules))


def test_shuffled_permutes_every_rule_once():
    _, full, _, _ = run("FULL")
    _, shuf, ab, _ = run("SHUFFLED_W")
    assert len(full.rules) == len(shuf.rules) and ab.n_merges == 0
    assert ab.n_permuted == len(shuf.rules)
    changed = 0
    for rf, rs in zip(full.rules, shuf.rules):
        assert np.array_equal(rf.center, rs.center)
        assert np.allclose(rs.w, rf.w[rs.sq4_perm])          # same values, the rule's own order
        changed += not np.allclose(rs.w, rf.w)
    assert changed > len(shuf.rules) // 2                     # not vacuous: most rules really change
    perms = {tuple(r.sq4_perm) for r in shuf.rules}
    assert len(perms) > 1                                     # one permutation per rule, not per run
    assert np.array_equal(full.current_feature_weights, shuf.current_feature_weights)   # R1 untouched


def test_shuffled_changes_predictions():
    c_full, *_ = run("FULL")
    c_shuf, *_ = run("SHUFFLED_W")
    assert not np.array_equal(c_full, c_shuf)


def test_no_w_sets_ones_and_keeps_structure():
    _, full, _, _ = run("FULL")
    _, now, _, _ = run("NO_W")
    assert len(full.rules) == len(now.rules)
    assert all(np.array_equal(a.center, b.center) for a, b in zip(full.rules, now.rules))
    assert all(np.all(r.w == 1.0) for r in now.rules)


def test_segments():
    s1 = build_stream(dict(CFG["stream"], n=200, drift_at=100), 0)
    assert sq4.segments(s1, 200) == (100, 100)
    s2cfg = json.loads((ROOT / "configs" / "protocol" / "s2_gauss_gradual.json").read_text())["stream"]
    s2 = build_stream(s2cfg, 0)
    assert sq4.segments(s2, len(s2.y)) == (9500, 10500)
    s3cfg = json.loads((ROOT / "configs" / "protocol" / "s3_gauss_stationary.json").read_text())["stream"]
    s3 = build_stream(dict(s3cfg, n=400), 0)
    assert sq4.segments(s3, 400) == (200, 200)
