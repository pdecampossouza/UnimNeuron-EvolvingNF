"""Optional River generators with explicit concepts and seeds.
This module is intentionally not imported by the dependency-light core.
"""
def agrawal_drift(seed, position=2500, width=1000):
    from river.datasets import synth
    return synth.ConceptDriftStream(
        stream=synth.Agrawal(classification_function=0, seed=int(seed)),
        drift_stream=synth.Agrawal(classification_function=2, seed=int(seed)+1),
        seed=int(seed)+2, position=position, width=width)


def moving_rbf(seed, change_speed=0.01, n_drift_centroids=10):
    from river.datasets import synth
    if change_speed <= 0 or n_drift_centroids <= 0:
        raise ValueError('Drifting RBF requires positive movement and centroid count')
    return synth.RandomRBFDrift(seed_model=int(seed),seed_sample=int(seed)+1,
                                change_speed=change_speed,n_drift_centroids=n_drift_centroids)
