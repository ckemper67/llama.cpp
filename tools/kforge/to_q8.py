#!/usr/bin/env python3
"""Speed file: copy a GGUF, with the BF16 tensors that match a pattern rounded to Q8_0. All else is copied byte for byte."""
import re, struct, sys
import numpy as np
src, dst, pat = sys.argv[1:4]
f = open(src, 'rb'); rd = lambda c: struct.unpack('<'+c, f.read(struct.calcsize('<'+c)))[0]
assert f.read(4) == b'GGUF'; ver = rd('I'); nt = rd('Q'); nk = rd('Q')
S = lambda: f.read(rd('Q')).decode('utf8')
F = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def V(t):
    if t == 8: return S()
    if t == 9:
        u = rd('I'); n = rd('Q')
        for _ in range(n): V(u)
        return None
    return rd(F[t])
kv0 = f.tell(); al = 32
for _ in range(nk):
    k = S(); v = V(rd('I'))
    if k == 'general.alignment': al = v
kv1 = f.tell()
T = [(S(), [rd('Q') for _ in range(rd('I'))], rd('I'), rd('Q')) for _ in range(nt)]
pad = lambda x: (x + al - 1)//al*al
data = pad(f.tell()); f.seek(0, 2); total = f.tell() - data
order = sorted(range(nt), key=lambda i: T[i][3])
end = {i: (T[order[p+1]][3] if p+1 < nt else total) for p, i in enumerate(order)}
conv = {i for i, t in enumerate(T) if t[2] == 30 and re.search(pat, t[0])}
size = {i: (int(np.prod(T[i][1]))//32*34 if i in conv else end[i]-T[i][3]) for i in range(nt)}
off = {}; o = 0
for i in order: off[i] = o; o = pad(o + size[i])
print(f'{len(conv)} tensors to Q8_0:', sorted({re.sub(r"blk\.\d+\.", "", T[i][0]) for i in conv}))
def q8(raw):
    x = (np.frombuffer(raw, '<u2').astype('<u4') << 16).view('<f4').reshape(-1, 32)
    d = np.abs(x).max(1)/127; inv = np.where(d > 0, 1/np.where(d > 0, d, 1), 0)
    b = np.empty(len(x), [('d', '<f2'), ('q', 'i1', 32)]); b['d'] = d
    y = x*inv[:, None]; b['q'] = np.trunc(y + np.copysign(0.5, y)); return b.tobytes()
with open(dst, 'xb') as g:
    f.seek(kv0); g.write(b'GGUF' + struct.pack('<IQQ', ver, nt, nk) + f.read(kv1-kv0))
    for i, (n, sh, ty, _) in enumerate(T):
        n = n.encode(); g.write(struct.pack('<Q', len(n)) + n + struct.pack('<I', len(sh)) + struct.pack(f'<{len(sh)}Q', *sh) + struct.pack('<IQ', 8 if i in conv else ty, off[i]))
    base = pad(g.tell())
    for i in order:
        g.seek(base + off[i]); f.seek(data + T[i][3]); left = end[i] - T[i][3]
        if i in conv:
            left = int(np.prod(T[i][1]))*2
        while left:
            b = f.read(min(left, 1 << 26)); left -= len(b); g.write(q8(b) if i in conv else b)
    g.truncate(max(g.tell(), base + o))
