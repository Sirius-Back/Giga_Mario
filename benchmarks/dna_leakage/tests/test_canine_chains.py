from collections import defaultdict

import pytest

from canine_chains import coherent, inventory, join, summarize, trace


def sql(key,parent=7,width=300):
    return f"{key}\t1985\t42\t0\t{width}\t{parent}\t1\t1\n"


def maf(key,x,y):
    return (f"a# id: {key}\n score=42\n"
            f"s canis_lupus_familiaris.1 {x} 300 + 3000 {'A'*300}\n"
            f"s felis_catus.A1 {y} 300 - 3000 {'C'*300}\n\n").encode()


def test_groups_come_from_sql_not_block_id_score_or_order():
    table=inventory([sql(2),sql(3,99),sql(1)])
    tracks=defaultdict(list)
    source=trace([maf(1,0,50)+maf(2,400,400),maf(3,900,900)],table,{},tracks)
    positions=[dict(dog="1",dog_start=str(x),cat="A1",cat_start=str(2700-y),reverse="1",
                    width="300",matches="0",band="lt70",intergenic="1",unique_maf="1")
               for x,y in [(0,50),(400,400),(900,900)]]
    rows=join(source,positions)
    assert not table and list(tracks)==[7,99]
    for r in rows:r["coherent"]=int(coherent(tracks[r["parent"]]))
    result=summarize(rows,["spans"])
    assert result[0]["blocks"]==3 and result[0]["chains"]==2 and result[0]["largest"]==2
    assert result[3]["chains"]==2 and result[4]["chains"]==0


@pytest.mark.parametrize("record",[
    ("1","A2",True,300,600,300,600),("1","A1",False,300,600,300,600),
    ("1","A1",True,299,600,300,600),("1","A1",True,300,600,299,600),
    ("1","A1",True,300,600,0,50)])
def test_conflicting_parent_is_unresolved(record):
    assert not coherent([("1","A1",True,0,300,100,300),record])


def test_incomplete_or_duplicate_inventory_stops_join():
    for table in ([sql(1),sql(1)],[sql(1,0)],[sql(1,"\\N")],[sql(1).replace("1985","1999")]):
        with pytest.raises(ValueError):inventory(table)
    for data,table in [(maf(1,0,0),[sql(1),sql(2)]),(maf(1,0,0)*2,[sql(1)]),
                       (maf(1,0,0),[sql(1,width=301)])]:
        with pytest.raises(ValueError):
            list(trace([data],inventory(table),{},defaultdict(list)))


def test_wrong_position_prevents_parent_assignment():
    source=trace([maf(1,0,0)],inventory([sql(1)]),{},defaultdict(list))
    with pytest.raises(ValueError,match="Window mismatch"):join(source,[dict(dog="2")])
