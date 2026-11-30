from .features import FEATURE_NAMES


def is_valid_measurement_row(measurements):
    """Reject missing, negative, or implausibly large core measurements."""
    required = ["mean radius", "mean texture", "mean perimeter", "mean area"]
    if any(name not in measurements for name in required):
        return False
    if any(float(measurements[name]) <= 0 for name in required):
        return False
    if float(measurements["mean radius"]) > 50:
        return False
    if float(measurements["mean texture"]) > 100:
        return False
    if float(measurements["mean perimeter"]) > 400:
        return False
    if float(measurements["mean area"]) > 10000:
        return False
    return all(name in measurements for name in FEATURE_NAMES)