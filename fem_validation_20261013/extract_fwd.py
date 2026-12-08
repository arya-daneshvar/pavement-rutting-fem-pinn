from pathlib import Path
import pymssql,json,time,shutil,subprocess,hashlib
import pandas as pd
P=Path(__file__).resolve().parent
pw=json.loads((P/'.sql_credentials.json').read_text())['password']
for attempt in range(30):
    try:
        connection=pymssql.connect(server='127.0.0.1',port=14331,user='sa',password=pw,login_timeout=3,timeout=300,autocommit=True)
        break
    except pymssql.Error:
        if attempt==29:raise
        time.sleep(2)
cursor=connection.cursor(as_dict=True)
cursor.execute("RESTORE FILELISTONLY FROM DISK=N'/audit_source/fwd.bak'")
files=cursor.fetchall();(P/'FWD_BACKUP_FILELIST.json').write_text(json.dumps(files,default=str,indent=2))
needed=sum(int(f['Size']) for f in files)+5*2**30
guest=subprocess.check_output(['docker','exec','rutting-validation-20261013','df','-Pk','/var/opt/mssql'],text=True)
guest_free=int(guest.strip().splitlines()[-1].split()[3])*1024
assert min(shutil.disk_usage(P).free,guest_free)>needed,'insufficient safe restore capacity'
cursor.execute("SELECT name FROM sys.databases WHERE name='rutting_validation_fwd'")
assert not cursor.fetchall(),'refuse replacing existing database'
moves=[]
for i,f in enumerate(files):
    logical=f['LogicalName'].replace("'","''")
    moves.append(f"MOVE N'{logical}' TO N'/var/opt/mssql/data/rutting_validation_{i}.{'ldf' if f['Type']=='L' else 'mdf'}'")
print('Restoring isolated FWD backup',flush=True)
cursor.execute("RESTORE DATABASE rutting_validation_fwd FROM DISK=N'/audit_source/fwd.bak' WITH "+','.join(moves))
while cursor.nextset():pass
cursor.execute('USE rutting_validation_fwd')
cursor.execute('SELECT TABLE_NAME,COLUMN_NAME,DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS')
schema=cursor.fetchall();pd.DataFrame(schema).to_csv(P/'FWD_SQL_SCHEMA.csv',index=False)
tables={r['TABLE_NAME'] for r in schema}
target=P/'extracts/FWD_DROP_DATA';target.mkdir(exist_ok=True)
manifest=[]
for table in sorted(tables):
    cols={r['COLUMN_NAME'] for r in schema if r['TABLE_NAME']==table}
    if not {'STATE_CODE','SHRP_ID'}.issubset(cols):continue
    cursor.execute(f'SELECT * FROM [{table}] WHERE STATE_CODE=%s AND SHRP_ID=%s',(50,'1002'))
    rows=cursor.fetchall()
    if rows:
        path=target/f'{table}.csv';pd.DataFrame(rows).to_csv(path,index=False)
        manifest.append(dict(table=table,rows=len(rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    print(table,len(rows),flush=True)
(P/'FWD_SQL_EXTRACT_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
connection.close()
