"""Landlord HP, contract selection and delayed activation (v1.2.24)."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pure_fine_print import DATA,FinePrint
from pure_items import CATALOG,DATA as ITEMS,GROUPS,acquire_item

class Landlord:
    def __init__(self,floor,rng):
        self.floor=floor;self.rng=rng;self.max_hp=1500 if floor>=13 else 1000 if floor>=11 else 750
        self.hp=self.max_hp;self.counter=0;self.active=False
        self.available=[4,*range(8,38)];self.fine_print=[];self.queued=[];self.stolen_symbols=[];self.stolen_items=[]
    def select(self,pool,inventory,items):
        # Native possible_fine_print is an integer array, while the filtering
        # pass erases strings. Keep its observed behavior, including low-floor
        # hard contracts. Symbol/item absence is handled by the retry loop.
        pool=list(pool);counts_symbols=Counter(s.type for s in inventory);first=None
        while pool:
            index=self.rng.randrange(len(pool));num=pool[index];fp=deepcopy(DATA[str(num)]);counts={}
            t=fp['reliant_types'];g=fp['reliant_groups']
            if t:
                if t.startswith('item_'):counts={i.type:i.count for i in items if i.type==t[5:]}
                else:counts={t:counts_symbols[t]}
            if g:
                if g.startswith('item_'):counts={i.type:i.count for i in items if g[5:] in ITEMS[i.type]['groups']}
                else:counts={t:counts_symbols[t] for t,groups in GROUPS.items() if g in groups}
            if num in (1,2,3):counts={i.type:i.count for i in items if ITEMS[i.type]['rarity']==('common','uncommon','rare')[num-1]}
            if num in (5,6,7):counts={t:c for t,c in counts_symbols.items() if CATALOG['symbols'][t]['rarity']==('common','uncommon','rare')[num-5]}
            highest=max(counts.values(),default=0);possible=[t for t,n in counts.items() if n==highest]
            if possible and fp['dynamic']:target=self.rng.choice(possible)
            elif not fp['dynamic'] and index not in (1,2,3,5,6,7):target=None;highest=1
            else:target=None
            if highest==0:
                if t:target=t[5:] if t.startswith('item_') else t
                elif g:
                    fallback=[k for k,v in (ITEMS if g.startswith('item_') else CATALOG['symbols']).items() if (g[5:] if g.startswith('item_') else g) in v['groups']]
                    target=self.rng.choice(fallback) if fallback else None
            fp.update(num=num,dynamic_icon=target)
            if first is None:first=fp
            if highest:return fp
            pool.pop(index)
        return first
    def damage(self,amount,run):
        if not self.active or amount<=0:return
        amount=min(amount,self.hp);self.hp-=amount;self.counter+=amount
        if self.hp<=0:
            self.active=False;self.fine_print.clear();self.queued.clear()
            for t in self.stolen_items:run.items=acquire_item(run.items,t,dict(history=run.history,persistent=run.persistent))
            for t in self.stolen_symbols:run.acquire_symbols([t])
            self.stolen_items.clear();self.stolen_symbols.clear();run.phase='won';return
        threshold=self.max_hp//10;multiplier=3 if self.floor>=20 else 2 if self.floor>=17 else 1
        while self.counter>=threshold:
            for _ in range(multiplier):
                pool=[n for n in self.available if n not in {f['num'] for f in self.fine_print+self.queued}]
                if pool:self.queued.append(self.select(pool,run.inventory,run.items))
            self.counter-=threshold
    def activate(self,run):
        queued=self.queued;self.queued=[]
        for fp in queued:
            self.fine_print.append(fp);num=fp['num'];target=fp['dynamic_icon']
            if num in (1,2,3):
                item=next((i for i in run.items if i.type==target),None)
                if item:
                    if item.count==1:run.items.remove(item)
                    else:run.items[run.items.index(item)]=replace(item,count=item.count-1)
                    self.stolen_items.append(target)
            elif num in (5,6,7):
                symbol=next((s for s in run.inventory if s.type==target),None)
                if symbol:run.inventory.remove(symbol);self.stolen_symbols.append(target)
            elif num in (4,14):run.acquire_symbols(['dud' if num==4 else 'hex_of_destruction'])
    @property
    def rules(self):return FinePrint(self.fine_print)
