# Migration guide

Keep imports from `ENF_UnimNeuron_Safe.py` and `ENF_UnimNeuron_PA.py` for historical reproduction. Import `ENFUnimSafeEnhanced` / `ENFUnimPAEnhanced` from `enhanced` for the restored candidate. For the conservative comparator, import from `enhanced.models_conservative`. The constructor rejects ignored parameters rather than mapping them to unrelated values. In particular, historical `safe_threshold`, `min_firing_for_update`, `drift_sensitivity`, `use_PA_I`, `margin_threshold`, `decay_rate`, and PA `tau_merge` are not implemented or silently accepted.

The Safe restoration has two independent controls:

```python
from enhanced import ENFUnimSafeEnhanced
m = ENFUnimSafeEnhanced(2, 2, max_rules=5)
# previous conservative behavior:
m_control = ENFUnimSafeEnhanced(2, 2, max_rules=5,
    min_rules_for_merge=5, min_support_for_merge=10,
    min_candidate_support=10, merge_before_eviction=False,
    refresh_existing_weights=False)
```

In the new paired runner the names `Safe-merge-only`, `Safe-refresh-only`, `Safe-corrected`, and `Safe-Enhanced` form a two-factor ablation. `Safe-original` remains the exact historical learning implementation with an observation-only event counter. The PA original and repaired variants use the original active `C=.25` in the historical experiment. The Safe variants share the original experiment's active `tau_merge=.62` (library default `.7`).

Do not compare causal scores directly to published legacy full-stream-scaled results. Use the same input hash and evaluation prefix. The new runners report `accuracy`, `balanced_accuracy`, `macro_f1`, rule counts, and structural event totals, with arrays for further analysis. Warmup observations are excluded from scored metrics, and event totals include warmup. No fixed conjunction is exported for dynamic aggregation. See README for execution commands.
