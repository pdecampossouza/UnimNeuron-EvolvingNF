"""Corrective baseline on top of pinned historical modules.

Author-approved restoration: candidate merging before eviction and periodic Safe relevance refresh.
No new admission, retention, semantic merging or inference policy.
"""
from collections import Counter, deque
from numbers import Integral
import warnings
import numpy as np
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe, rule_similarity
from ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA


def _integer(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _bounded(name, value, low, high):
    if not np.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be in [{low}, {high}]')
    return float(value)


def _positive(name, value):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(value)


class _Audit:
    def _init_audit(self, event_log_size):
        self.events = deque(maxlen=_integer('event_log_size', event_log_size, 0))
        self.event_counts = Counter()
        self._next_rule_id = 0
        self._created_this_step = False

    def _emit(self, event, rule, **fields):
        self.event_counts[event] += 1
        if self.events.maxlen:
            self.events.append(dict(t=int(self.K), event=event, rule_id=rule.rule_id,
                                    support=int(rule.support), **fields))

    def _register(self, rule):
        rule.rule_id = self._next_rule_id
        self._next_rule_id += 1
        self._created_this_step = True
        self._emit('creation_attempt', rule)

    def _index(self, rule_id):
        return next((i for i, r in enumerate(self.rules) if r.rule_id == rule_id), None)

    def _record_before(self, x):
        self._created_this_step = False
        before = {r.rule_id: (int(r.support), r.center.copy()) for r in self.rules}
        return before

    def _record_adaptation(self, before):
        if self._created_this_step:
            return None
        changed = []
        for r in self.rules:
            if r.rule_id in before and r.support > before[r.rule_id][0]:
                self._emit('adaptation', r, displacement=float(np.linalg.norm(r.center-before[r.rule_id][1])))
                changed.append(r.rule_id)
        if len(changed) > 1:
            raise RuntimeError('Expected at most one adapted antecedent per observation')
        return changed[0] if changed else None

    def _victim_index(self, candidate_id):
        # Exact historical tie-breaking: lowest index, including the candidate.
        return min(range(len(self.rules)), key=lambda i: self.rules[i].support)

    def _removed(self, rule, event, **fields):
        self._emit(event, rule, **fields)

    def rule_snapshot(self):
        result = []
        for i, r in enumerate(self.rules):
            row = dict(rule_id=r.rule_id, center=r.center.copy(), sigma=float(r.sigma),
                       support=int(r.support), weights=r.w.copy())
            if hasattr(r, 'class_counts'):
                row['class_counts'] = r.class_counts.copy()
            elif self.W is not None:
                row['consequent'] = self.W[i+1].copy()
            result.append(row)
        return result

    def explain_one(self, x):
        from .explanations import explain_one
        return explain_one(self, x)


def _common(n_features, n_classes, max_rules, e, act_min_update, dist_safe_factor, random_state):
    n_features = _integer('n_features', n_features)
    n_classes = _integer('n_classes', n_classes, 2)
    if max_rules is not None:
        max_rules = _integer('max_rules', max_rules)
    if random_state is not None:
        warnings.warn('random_state is accepted for API compatibility; these learners are deterministic.',
                      UserWarning, stacklevel=3)
    return dict(n_features=n_features, n_classes=n_classes, max_rules=max_rules,
                e=_bounded('e', e, 0, 1), act_min_update=_bounded('act_min_update', act_min_update, 0, 1),
                dist_safe_factor=_positive('dist_safe_factor', dist_safe_factor), random_state=random_state)


class ENFUnimSafeEnhanced(_Audit, EvolvingNeuroFuzzyUnimSafe):
    """Correct candidate identity, enable original candidate-to-resident merging,
    refresh existing Safe weights using the original global estimator.

    The historical post-eviction and frozen-weight settings remain available
    for controlled comparisons. No mature-pair search or new retention policy.
    """
    def __init__(self, n_features, n_classes, *, max_rules=None, e=0.5,
                 act_min_update=0.3, dist_safe_factor=3.0, forget_counts=0.99,
                 buffer_size_separability=200, tau_merge=0.7, min_rules_for_merge=2,
                 min_support_for_merge=2, min_candidate_support=1,
                 merge_before_eviction=True, refresh_existing_weights=True,
                 event_log_size=1000, random_state=None):
        params = _common(n_features, n_classes, max_rules, e, act_min_update, dist_safe_factor, random_state)
        super().__init__(**params, forget_counts=_bounded('forget_counts', forget_counts, 0, 1),
                         buffer_size_separability=_integer('buffer_size_separability', buffer_size_separability),
                         tau_merge=_bounded('tau_merge', tau_merge, 0, 1),
                         min_rules_for_merge=_integer('min_rules_for_merge', min_rules_for_merge, 1),
                         min_support_for_merge=_integer('min_support_for_merge', min_support_for_merge))
        self._init_audit(event_log_size)
        self._pending_candidate_id = None
        self.min_candidate_support = _integer('min_candidate_support', min_candidate_support)
        if not isinstance(merge_before_eviction, bool) or not isinstance(refresh_existing_weights, bool):
            raise TypeError('merge_before_eviction and refresh_existing_weights must be bool')
        self.merge_before_eviction = merge_before_eviction
        self.refresh_existing_weights = refresh_existing_weights

    def _create_rule(self, x, y, sigma):
        # Bypass the old implicit eviction; the newly allocated identity is explicit.
        limit = self.max_rules
        self.max_rules = None
        try:
            super()._create_rule(x, y, sigma)
        finally:
            self.max_rules = limit
        candidate = self.rules[-1]
        self._register(candidate)
        cid = candidate.rule_id
        # Candidate is still present. A successful merge absorbs only this candidate.
        if self.merge_before_eviction and self._merge_candidate(cid):
            self._emit('creation_absorbed', candidate)
            self._pending_candidate_id = None
            return
        if limit is not None and len(self.rules) > limit:
            victim = self.rules.pop(self._victim_index(cid))
            self._removed(victim, 'creation_rejected' if victim.rule_id == cid else 'eviction', candidate_id=cid)
        retained = self._index(cid) is not None
        self._pending_candidate_id = cid if retained and not self.merge_before_eviction else None
        if retained:
            self._emit('creation_admitted', candidate)

    def _maybe_merge_last_rule(self):
        # Preserve original ordering (eviction first), but never confuse a
        # rejected new rule with the last old resident. Consume the ID once.
        cid = self._pending_candidate_id
        self._pending_candidate_id = None
        if cid is not None:
            return self._merge_candidate(cid)
        return False

    def _merge_candidate(self, candidate_id):
        i = self._index(candidate_id)
        if i is None or len(self.rules) <= self.min_rules_for_merge or len(self.rules) < 2:
            return False
        candidate = self.rules[i]
        if candidate.support < self.min_candidate_support:
            return False
        self._emit('merge_check', candidate)
        # Preserve original argmax-before-support logic, including ties.
        similarities = [(rule_similarity(candidate, r), j)
                        for j, r in enumerate(self.rules) if j != i]
        if not similarities:
            return False
        sim, j = max(similarities, key=lambda v: (v[0], -v[1]))
        if sim < self.tau_merge or self.rules[j].support < self.min_support_for_merge:
            return False
        survivor = self.rules[j]
        total = survivor.support + candidate.support
        a, b = survivor.support / total, candidate.support / total
        survivor.center = a * survivor.center + b * candidate.center
        survivor.sigma = float(a * survivor.sigma + b * candidate.sigma)
        survivor.w = a * survivor.w + b * candidate.w
        # Preserve historical weighted-average histogram formula; NOT a guarantee of prediction preservation.
        survivor.class_counts = a * survivor.class_counts + b * candidate.class_counts
        survivor.support = total
        self.rules.pop(i)
        self._removed(candidate, 'merge', survivor_id=survivor.rule_id, similarity=float(sim))
        return True

    def _update_one(self, x, y):
        before = self._record_before(x)
        super()._update_one(x, y)
        self._record_adaptation(before)
        # Original update occurs after the consequent update, every 50 labels.
        # Copy the already computed global weights to all current rules; no new estimator.
        if self.refresh_existing_weights and self.K % 50 == 0:
            for r in self.rules:
                r.w = self.current_feature_weights.copy()
            self.event_counts['relevance_refresh'] += 1
        # On the original first-observation branch no merge was scheduled.
        self._pending_candidate_id = None


class ENFUnimPAEnhanced(_Audit, EvolvingNeuroFuzzyUnimPA):
    """Strict configuration and atomic rule/W alignment. No PA merging is implied."""
    def __init__(self, n_features, n_classes, *, max_rules=None, e=0.5,
                 act_min_update=0.3, dist_safe_factor=3.0, C=1.0,
                 event_log_size=1000, random_state=None):
        params = _common(n_features, n_classes, max_rules, e, act_min_update, dist_safe_factor, random_state)
        super().__init__(**params, C=_positive('C', C))
        self._init_audit(event_log_size)

    def _ensure_W_dim(self):
        if self.W is None and not self.rules:
            self.W = np.zeros((1, self.n_classes), dtype=float)
        if self.W is None or self.W.shape != (len(self.rules)+1, self.n_classes):
            raise RuntimeError('Rule/W alignment violated; implicit resizing is forbidden')

    def _create_rule(self, x, sigma):
        self._ensure_W_dim()
        limit = self.max_rules
        self.max_rules = None
        try:
            super()._create_rule(x, sigma)
        finally:
            self.max_rules = limit
        candidate = self.rules[-1]
        self._register(candidate)
        self.W = np.vstack((self.W, np.zeros((1, self.n_classes), dtype=float)))
        cid = candidate.rule_id
        if limit is not None and len(self.rules) > limit:
            idx = self._victim_index(cid)
            victim = self.rules.pop(idx)
            self.W = np.delete(self.W, idx+1, axis=0)
            self._removed(victim, 'creation_rejected' if victim.rule_id == cid else 'eviction', candidate_id=cid)
        if self._index(cid) is not None:
            self._emit('creation_admitted', candidate)
        self._ensure_W_dim()

    def _update_one(self, x, y):
        before = self._record_before(x)
        super()._update_one(x, y)
        self._record_adaptation(before)
        self._ensure_W_dim()
