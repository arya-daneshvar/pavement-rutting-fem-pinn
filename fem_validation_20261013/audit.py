"""Read-only section audit; sources remain unchanged, no model fitting."""
from pathlib import Path
import csv, io, json, re, subprocess, hashlib, concurrent.futures, time
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
def run(args, **kw):
    return subprocess.run(args,capture_output=True,text=True,errors='replace',timeout=180,**kw)
def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(rows[0])
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def audit_db(db):
    name=db.parent.name.replace('SDR39 - ','')
    schema=run(['mdb-schema',str(db),'postgres'])
    (OUT/'schemas').mkdir(exist_ok=True)
    (OUT/'schemas'/f'{name}.sql').write_text(schema.stdout)
    tables=run(['mdb-tables','-1',str(db)]).stdout.splitlines()
    blocks={m.group(1).upper():m.group(2) for m in re.finditer(r'CREATE TABLE IF NOT EXISTS "([^"]+)"\s*\((.*?)\);',schema.stdout,re.S)}
    inventory=[]
    for table in tables:
        columns=[c.upper() for c in re.findall(r'"([^"]+)"\s',blocks.get(table.upper(),''))]
        base=dict(database=str(db.relative_to(ROOT)),table=table,columns=';'.join(columns),status='',section_rows=0,construction_counts='',date_ranges='',record_status_counts='',extract='')
        if not {'STATE_CODE','SHRP_ID'}.issubset(columns):
            base['status']='NO_DIRECT_SECTION_KEY';inventory.append(base);continue
        try:
            p=run(['mdb-sql','-P','-F','-d','\t',str(db)],input=f"select * from [{table}] where STATE_CODE = 50 and SHRP_ID = '1002';\n")
            if p.returncode or p.stderr.strip():
                exported=run(['mdb-export',str(db),table])
                if exported.returncode:raise RuntimeError(exported.stderr[:500])
                rows=[r for r in csv.DictReader(io.StringIO(exported.stdout)) if str(r.get('STATE_CODE')) in ('50','50.00') and str(r.get('SHRP_ID'))=='1002']
            else:
                rows=list(csv.DictReader(io.StringIO(p.stdout),delimiter='\t'))
            if any(str(r.get('STATE_CODE')) not in ('50','50.00') or str(r.get('SHRP_ID'))!='1002' for r in rows):
                raise RuntimeError('section filter integrity failed')
            base['section_rows']=len(rows);base['status']='FOUND' if rows else 'ZERO_SECTION_ROWS'
            if rows:
                path=OUT/'extracts'/name/f'{table}.csv';write_csv(path,rows)
                base['extract']=str(path.relative_to(ROOT))
                for col,key in [('CONSTRUCTION_NO','construction_counts'),('RECORD_STATUS','record_status_counts')]:
                    counts={}
                    for r in rows:counts[r.get(col,'')]=counts.get(r.get(col,''),0)+1
                    base[key]=json.dumps(counts,sort_keys=True)
                dates={}
                for c in columns:
                    if 'DATE' in c:
                        values=sorted({r.get(c,'') for r in rows if r.get(c,'')})
                        if values:dates[c]={'distinct':len(values),'examples':values[:3]+values[-3:]}
                base['date_ranges']=json.dumps(dates)
        except Exception as e:
            base['status']='ERROR';base['date_ranges']=str(e)
        inventory.append(base)
    print(name, len(inventory),sum(r['status']=='FOUND' for r in inventory),flush=True)
    return inventory
if __name__=='__main__':
    databases=sorted((ROOT/'01 - LTPP/SDR').rglob('*.accdb'))
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(audit_db,databases):rows.extend(batch)
    write_csv(OUT/'TABLE_INVENTORY.csv',rows)
    manifest=[]
    for db in databases:
        h=hashlib.sha256()
        with db.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        manifest.append(dict(path=str(db.relative_to(ROOT)),bytes=db.stat().st_size,sha256=h.hexdigest()))
    (OUT/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    (OUT/'AUDIT_SUMMARY.json').write_text(json.dumps(dict(section='50-1002',construction='all construction numbers extracted; CN1 must be filtered for historical model',databases=len(databases),tables=len(rows),found_tables=sum(r['status']=='FOUND' for r in rows),errors=[r for r in rows if r['status']=='ERROR'],scope='local SDR39 Access databases; SQL backup tables and indirect station-keyed climate require separate joins'),indent=2))
