import numpy as np

from dvbl.models import DVBL


def test_dvbl_shapes_and_history():
    rng = np.random.default_rng(0)
    X = rng.random((16, 40))
    model = DVBL(n_atoms=12, max_iter=3, ista_steps=10, seed=0)
    model.fit(X)
    assert model.phi_.shape == (16, 12)
    assert len(model.history_) >= 1
    X_hat, A = model.reconstruct(X)
    assert X_hat.shape == X.shape
    assert A.shape == (12, 40)
