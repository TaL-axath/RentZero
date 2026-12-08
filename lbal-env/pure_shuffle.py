"""Original five-reel shuffle, visible rows, and nice-empty replacement."""
from collections import Counter


def draw_inventory(size,rng,*,pool_order=None,empty_reverse=None,with_reels=False):
    if type(size) is not int or size<0:raise ValueError('Invalid inventory size')
    pool=list(range(size))+[None]*max(0,25-size)
    if pool_order is None:rng.shuffle(pool)
    else:
        if Counter(pool_order)!=Counter(pool):raise ValueError('Invalid pool permutation')
        pool=list(pool_order)
    board=[None]*20;offscreen=[];empties=[];reels=[];visible={}
    for col in range(5):
        reel=pool[col::5]
        records=[];reels.append(records)
        for index,symbol in enumerate(reel):
            row=(index+col+1)%len(reel)-1
            records.append([row,symbol])
            if 0<=row<4:
                pos=row*5+col;board[pos]=symbol
                visible[pos]=(col,index)
                if symbol is None:empties.append(pos)
            elif symbol is not None:offscreen.append((col,index,symbol))
    if empty_reverse is None:rng.shuffle(empties)
    elif empty_reverse:empties.reverse()
    for pos,(col,index,symbol) in zip(empties,offscreen):
        board[pos]=symbol
        dc,di=visible[pos];reels[dc][di][1]=symbol;reels[col][index][1]=None
    return (tuple(board),reels) if with_reels else tuple(board)
