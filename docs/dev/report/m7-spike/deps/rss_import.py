"""RSS after `import skops.io` + sklearn.linear_model, plain or via the project helper. usage: rss_import.py plain|helper"""
import sys

import psutil

if sys.argv[1] == "plain":
    import skops.io  # noqa: F401
else:
    from mlops_factory.skops_io import skops_io

    skops_io()
import sklearn.linear_model  # noqa: F401

print(sys.argv[1], "rss_mib", round(psutil.Process().memory_info().rss / 2**20), "torch_loaded", "torch" in sys.modules)
