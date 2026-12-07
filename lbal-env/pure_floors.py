"""Unmodded apartment-floor rules from the local v1.2.24 scripts."""
RENTS=(25,50,100,150,225,300,350,425,575,625,675,777)

def floor_rules(floor):
    if type(floor) is not int or not 1<=floor<=20:raise ValueError('Floor must be 1..20')
    rents=list(RENTS)
    for paid,threshold in ((6,2),(7,3),(8,18),(9,6),(10,8)):
        if floor>=threshold:rents[paid]+=25
    duds=3 if floor>=12 else 2 if floor>=7 else 1 if floor>=5 else 0
    assistance=[1,1,1] if floor>=16 else [1,1,2] if floor>=9 else [2,1,2] if floor>=4 else [2,2,2]
    return dict(rents=rents,initial_duds=duds,assistance=assistance,dud_period=15 if floor>=19 else 20 if floor>=14 else 25 if floor>=10 else 0,boss_hp=1500 if floor>=13 else 1000 if floor>=11 else 750)
