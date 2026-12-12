"""Save XGBoost trees in its portable model format within the Joblib bundle."""
from copy import copy

import joblib


def _restore_xgb_classifier(params, raw_model):
    from xgboost import XGBClassifier

    model = XGBClassifier(**params)
    model.load_model(bytearray(raw_model))
    return model


class _PortableXGBPayload:
    """Serialize fitted trees as UBJSON, then reconstruct the classifier on load."""

    def __init__(self, model):
        self.params = model.get_params()
        self.raw_model = bytes(model.get_booster().save_raw(raw_format="ubj"))

    def __reduce__(self):
        return _restore_xgb_classifier, (self.params, self.raw_model)


def save_bundle(bundle, path):
    """Preserve pipeline and calibrator while avoiding XGBoost memory snapshots."""
    portable = dict(bundle)
    pipeline = copy(bundle["model"])

    try:
        from xgboost import XGBClassifier
    except ImportError:
        XGBClassifier = None

    if XGBClassifier is not None and isinstance(
        pipeline.named_steps["model"], XGBClassifier
    ):
        pipeline.steps = [
            (name, _PortableXGBPayload(step) if name == "model" else step)
            for name, step in pipeline.steps
        ]
        portable["model"] = pipeline

    joblib.dump(portable, path, compress=3)
