"""DFS ordering and inventory helpers shared by training and benchmark construction."""
from collections import Counter, defaultdict

def dfs(order,parent):
    kids=defaultdict(list)
    for v in order[1:]:kids[parent[v][0]].append(v)
    result=[];stack=[order[0]]
    while stack:
        v=stack.pop();result.append(v);stack.extend(reversed(kids[v]))
    return result

def check_dfs(tree):
    active=[0]
    for edge in tree.edges:
        if edge.parent not in active:return False
        active=active[:active.index(edge.parent)+1]+[edge.child]
    return True

def inventory(lines):
    return Counter(line.split(' ',1)[1] for line in lines if ' | ' in line)
