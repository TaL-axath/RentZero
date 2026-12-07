"""Landlord contract modifiers, independent of scene/animation state."""
import json
from pathlib import Path
DATA=json.loads(Path(__file__).with_name('fine-print-catalog.json').read_text())

class FinePrint:
    def __init__(self,entries=()):
        self.entries=[dict(DATA[str(e['num'])],**e) for e in entries]
    def has(self,num,t=None):
        for entry in self.entries:
            if entry['num']==num and (t is None or entry.get('dynamic_icon')==t):return True
        return False
    def no_effect(self,t):return self.has(15,t) or self.has(37,t)
    def indestructible(self,t):return self.has(10,t) or self.has(36,t) or t=='coin' and self.has(20) or t=='egg' and self.has(21)
    def removable(self,t):return t!='dud' and not (self.has(36,t) or t=='coin' and self.has(20) or t=='egg' and self.has(21))
    def modifiers(self,t,rarity):
        bonus=0;multiplier=1
        for e in self.entries:
            n=e['num'];v=e['values'];target=e.get('dynamic_icon')
            if (n in (27,29,33,35) and target==t) or n==29 and t=='d3' or n==35 and t=='d5':bonus-=v[0]
            if n==26 and rarity=='very_rare':bonus-=v[0]
            if n==19 and target==t or n==28 and t=='dwarf' or n==32 and t=='monkey':multiplier*=v[0]/100
        return bonus,multiplier
