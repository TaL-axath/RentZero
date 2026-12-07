"""Original five-reel shuffle, visible rows, and nice-empty replacement."""
from collections import Counter


def draw_inventory(size,rng,*,pool_order=None,empty_reverse=None):
    if type(size) is not int or size<0:raise ValueError('Invalid inventory size')
    pool=list(range(size))+[None]*max(0,25-size)
    if pool_order is None:rng.shuffle(pool)
    else:
        if Counter(pool_order)!=Counter(pool):raise ValueError('Invalid pool permutation')
        pool=list(pool_order)
    board=[None]*20;offscreen=[];empties=[]
    for col in range(5):
        reel=pool[col::5]
        for index,symbol in enumerate(reel):
            row=(index+col+1)%len(reel)-1
            if 0<=row<4:
                pos=row*5+col;board[pos]=symbol
                if symbol is None:empties.append(pos)
            elif symbol is not None:offscreen.append(symbol)
    if empty_reverse is None:rng.shuffle(empties)
    elif empty_reverse:empties.reverse()
    for pos,symbol in zip(empties,offscreen):board[pos]=symbol
    return tuple(board)
