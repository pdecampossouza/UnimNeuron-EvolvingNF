"""Numerically faithful, observation-specific explanations (no human-subject claims)."""
import numpy as np
from ENF_UnimNeuron_Safe import gaussian_membership, unim_aggregate


def explain_one(model, x):
    x = np.asarray(x, dtype=float).ravel()
    if x.shape != (model.n_features,) or not np.all(np.isfinite(x)):
        raise ValueError('Expected one finite feature vector')
    details = []
    for r in model.rules:
        a = gaussian_membership(x, r.center, r.sigma)
        h = r.w*a + (1-r.w)*model.e
        le, ge = bool(np.all(h <= model.e)), bool(np.all(h >= model.e))
        regime = 'AND' if le and not ge else 'OR' if ge and not le else 'COMP'
        act = unim_aggregate(h, model.e)
        details.append(dict(rule_id=r.rule_id, regime=regime, all_neutral=le and ge,
                            memberships=a, contributions=h, activation=act,
                            support=int(r.support), neutral=float(model.e)))
    acts = np.array([r['activation'] for r in details], dtype=float)
    actual, _ = model._compute_rule_activations_and_dists(x)
    if not np.allclose(acts, actual, rtol=0, atol=1e-14):
        raise RuntimeError('Activation reconstruction does not match model')
    norm = acts/acts.sum() if acts.size and acts.sum()>0 else acts
    scores = np.zeros(model.n_classes)
    bias = None
    if hasattr(model, 'W'):
        if model.W is not None:
            bias = model.W[0].copy()
            scores = bias.copy() if len(details) else np.zeros(model.n_classes)
            for i, row in enumerate(details):
                row['contribution'] = norm[i]*model.W[i+1]
                scores += row['contribution']
            if details:
                # Match original PA matrix multiplication exactly at ties.
                scores = model._phi(x) @ model.W
    else:
        for i, row in enumerate(details):
            row['contribution'] = norm[i]*model.rules[i].class_probs()
            scores += row['contribution']
    for i, row in enumerate(details):
        row['normalized_activation'] = float(norm[i])
    return dict(rules=details, bias=bias, scores=scores, prediction=int(model._predict_one(x)),
                reconstructed_prediction=int(np.argmax(scores)))


def render_explanation(model, x):
    d = explain_one(model, x)
    text = ['UnimNeuron aggregation: observation-dependent, not a fixed conjunction.']
    for r in d['rules']:
        text.append(f"Rule {r['rule_id']}: {r['regime']} (all-neutral={r['all_neutral']}); "
                    f"activation={r['activation']:.12g}; normalized={r['normalized_activation']:.12g}")
    text.append(f"Prediction: {d['prediction']}; scores={d['scores'].tolist()}")
    return '\n'.join(text)


def export_rules(model, path):
    """Plain numeric snapshot; dynamic operator, not a linguistic XAI method."""
    import json
    from pathlib import Path
    def array(v):
        return v.tolist() if isinstance(v, np.ndarray) else v
    snapshot = [{k: array(v) for k, v in row.items()} for row in model.rule_snapshot()]
    result = dict(aggregation='UnimNeuron-style observation-dependent min/max/mean',
                  neutral=float(model.e),
                  conditions={'AND-like':'all h<=e and at least one h<e',
                              'OR-like':'all h>=e and at least one h>e',
                              'COMP-like':'otherwise (including all-neutral)'},
                  feature_contribution='h_j=w_j*a_j+(1-w_j)*e', rules=snapshot)
    if getattr(model, 'W', None) is not None:
        result['bias'] = model.W[0].tolist()
    Path(path).write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result
