from w5_project import *
if __name__=='__main__':
    print(w5_stats.install(),flush=True)
    globals()[sys.argv[1]](*sys.argv[2:])
