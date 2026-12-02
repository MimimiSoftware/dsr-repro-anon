import sys
print("python", sys.version.split()[0])
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch import failed:", type(e).__name__, e)
try:
    import numpy
    print("numpy", numpy.__version__)
except Exception as e:
    print("numpy import failed:", type(e).__name__, e)
try:
    import sklearn
    print("sklearn", sklearn.__version__)
except Exception as e:
    print("sklearn missing:", type(e).__name__)
try:
    import pkg_resources
    print("pkg_resources ok")
except Exception as e:
    print("pkg_resources missing:", type(e).__name__)
