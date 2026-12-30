# Copy the first few stored rows from the archive. No optimization.
import struct,json,zipfile,sys
def rows(file,name,n):
    with zipfile.ZipFile(file)as f:
        u=f.read(name+'.npy')
    assert u[:8]==b'\x93NUMPY\x01\x00'and u[10:26].startswith(b"{'descr': '<f8'")
    skip=10+int.from_bytes(u[8:10],'little')
    return list(struct.iter_unpack('<%dd'%n,u[skip:]))
def unpack(which):
    a={k:rows('models/p4rawPost.npz',k,s)for k,s in (('x',43),('v',43),('N',23*19))}
    return {str(j):[v[j]for v in a.values()]for j in which}
if __name__=='__main__':print(json.dumps(unpack(list(map(int,sys.argv[1:])))))
