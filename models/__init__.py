"""Model registry for FCTUnfold-Net."""

import json

from .fctunfold_net import FCTUnfoldNet

NET_NAME = "FCTUnfoldNet"
MODEL_CLASS = FCTUnfoldNet


def build_model(args=None, device=None, saved_args=None):
    """Construct the model from ``--model-args`` or from a checkpoint's args.

    Parameters
    ----------
    args:
        argparse namespace with ``model_args`` and ``frames`` (may be ``None``).
    device:
        Optional torch device.
    saved_args:
        ``checkpoint["args"]``; used by evaluation so that model settings do
        not need to be repeated on the command line.
    """
    saved_args = saved_args or {}
    raw = getattr(args, "model_args", None) or saved_args.get("model_args")
    cfg = parse_model_args(raw)
    T = getattr(args, "frames", None) or saved_args.get("frames") or 8
    cfg.setdefault("T", int(T))
    model = MODEL_CLASS(**cfg)
    return model.to(device) if device is not None else model


def _cast(value):
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    if "|" in value:
        return [_cast(item) for item in value.split("|") if item != ""]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_model_args(raw):
    """Parse model hyperparameters from JSON or ``key=value;...`` form.

    Examples
    --------
    ``'{"stages": 5, "refine_width": 16}'``
    ``'stages=5;refine_width=16;unfoldings=tt1|tt12|tt123|tr13|tr23'``
    """
    if not raw:
        return {}
    text = str(raw).strip()
    if text.startswith("{"):
        return json.loads(text)
    cfg = {}
    for item in text.replace(",", ";").split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Cannot parse --model-args item {item!r}; expected key=value or JSON"
            )
        key, value = item.split("=", 1)
        cfg[key.strip()] = _cast(value.strip())
    return cfg


def describe():
    return f"{NET_NAME} ({MODEL_CLASS.__module__}.{MODEL_CLASS.__name__})"
