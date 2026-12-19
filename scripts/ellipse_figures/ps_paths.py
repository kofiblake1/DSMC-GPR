"""Extract stroked vector paths (absolute page coordinates, points) from a
pdftops PostScript page. Used to digitize Chen et al. 2012 figures exactly.
Usage: python3 ps_paths.py page.ps  -> prints a summary of stroked paths."""
import sys, re, json
import numpy as np

def mul(A, B):  # PDF matrices [a b c d e f]; returns A*B (apply A then B)
    a, b, c, d, e, f = A; a2, b2, c2, d2, e2, f2 = B
    return [a*a2 + b*c2, a*b2 + b*d2, c*a2 + d*c2, c*b2 + d*d2,
            e*a2 + f*c2 + e2, e*b2 + f*d2 + f2]

def paths(fname):
    lines = open(fname).read().split('\n')
    start = next(i for i, l in enumerate(lines) if l.startswith('%%Page:'))
    ctm = [1, 0, 0, 1, 0, 0]; stack = []; cur = []; sub = []; out = []
    def T(x, y):
        a, b, c, d, e, f = ctm; return (a*x + c*y + e, b*x + d*y + f)
    for l in lines[start:]:
        t = l.split()
        if not t: continue
        op = t[-1]
        if l == 'q': stack.append(ctm[:])
        elif l == 'Q': ctm = stack.pop() if stack else [1, 0, 0, 1, 0, 0]
        elif op == 'cm' and l.startswith('['):
            M = [float(v) for v in l[1:l.index(']')].split()]; ctm = mul(M, ctm)
        elif op == 'm' and len(t) == 3:
            if len(sub) > 1: cur.append(sub)
            sub = [T(float(t[0]), float(t[1]))]
        elif op == 'l' and len(t) == 3: sub.append(T(float(t[0]), float(t[1])))
        elif op == 'c' and len(t) == 7: sub.append(T(float(t[4]), float(t[5])))
        elif op == 're' and len(t) == 5:
            x, y, w, h = map(float, t[:4])
            cur.append([T(x, y), T(x+w, y), T(x+w, y+h), T(x, y+h), T(x, y)])
        elif op in ('S', 's'):
            if len(sub) > 1: cur.append(sub)
            out += [np.array(s) for s in cur]; cur = []; sub = []
        elif op in ('f', 'f*', 'n', 'B', 'b', 'W', 'W*'):
            cur = []; sub = []
    return out

if __name__ == '__main__':
    P = paths(sys.argv[1])
    for i, p in enumerate(P):
        if len(p) >= 2:
            print(i, len(p), np.round(p.min(0), 1), np.round(p.max(0), 1))
