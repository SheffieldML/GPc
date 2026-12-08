"""Bulk kernel overrides in CKern.cpp that still loop element-wise (heuristic; CIP-005B evidence).

usage: python3 bulk_bodies.py PATH/TO/CKern.cpp

A body counts as element-wise if it calls computeElement/getGradParam/diagComputeElement,
or uses getVal/setVal/addVal without any BLAS call, workspace fill or bulk compute.
"""
import re,sys,collections
src=open(sys.argv[1]).read()
# find function definitions Class::method(...) { ... }
res=collections.defaultdict(dict)
for m in re.finditer(r'^[\w:<>\s\*&]*?\b(C\w+Kern)::(compute|getGradParams|diagCompute|getGradX|inducingGradX|inducingGradZ)\s*\(([^)]*)\)\s*(const)?\s*\{', src, re.M):
    cls,meth,args=m.group(1),m.group(2),m.group(3)
    if meth=='getGradX': meth='getGradX(vector)' if 'vector' in args else 'getGradX(point)'
    depth,i=1,m.end()
    while depth and i<len(src):
        depth+={'{':1,'}':-1}.get(src[i],0); i+=1
    body=src[m.end():i]
    elem=len(re.findall(r'\b(getVal|setVal|addVal)\(',body))
    per=len(re.findall(r'\b(computeElement|getGradParam|diagComputeElement)\(',body))
    blas=len(re.findall(r'\.(gemm|syrk|gemv|symm|trsm|potrf|dotMultiply|scale|axpy)\(|mapR2ToK|fill\w*Workspace|compute\(',body))
    key=f"{meth}"
    prev=res[cls].get(key,(0,0,0))
    res[cls][key]=(prev[0]+elem,prev[1]+per,prev[2]+blas)
loopy=collections.Counter(); total=collections.Counter()
for cls,d in res.items():
    for meth,(e,p,b) in d.items():
        total[meth]+=1
        if p>0 or (e>0 and b==0): loopy[meth]+=1
for meth in total: print(f"{meth:18} defined in {total[meth]:3} kernel classes; element-wise inside: {loopy[meth]}")
