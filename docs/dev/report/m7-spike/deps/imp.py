import sys, time, resource, importlib
mod = sys.argv[1]
t = time.time(); importlib.import_module(mod); dt = time.time() - t
print(f"{mod} import_s={dt:.2f} maxrss_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.0f}")
