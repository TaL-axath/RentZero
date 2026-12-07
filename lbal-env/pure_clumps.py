"""Connected symbol components with item-modified adjacency."""
def components(cells,neighbors,eligible=lambda s:s.type!='empty',same=lambda a,b:a.type==b.type):
    remaining={n for n,s in enumerate(cells) if eligible(s)};result=[]
    while remaining:
        start=min(remaining);remaining.remove(start);stack=[start];part=[]
        while stack:
            n=stack.pop();part.append(n)
            for j in neighbors(n):
                if j in remaining and same(cells[n],cells[j]):remaining.remove(j);stack.append(j)
        result.append(part)
    return result
