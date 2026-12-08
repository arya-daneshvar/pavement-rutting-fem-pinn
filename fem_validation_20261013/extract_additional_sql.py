from pathlib import Path
import pymssql,json,time,shutil,subprocess,hashlib
import pandas as pd
P=Path(__file__).resolve().parent
pw=json.loads((P/'.sql_credentials.json').read_text())['password']
for attempt in range(30):
    try:
        connection=pymssql.connect(server='127.0.0.1',port=14331,user='sa',password=pw,login_timeout=3,timeout=600,autocommit=True);break
    except pymssql.Error:
        if attempt==29:raise
        time.sleep(2)
cursor=connection.cursor(as_dict=True);manifest=[]
for source in ['backcal','axles']:
    cursor.execute(f"RESTORE FILELISTONLY FROM DISK=N'/audit_source/{source}.bak'")
    files=cursor.fetchall();(P/f'{source.upper()}_BACKUP_FILELIST.json').write_text(json.dumps(files,default=str,indent=2))
    needed=sum(int(f['Size']) for f in files)+5*2**30
    guest=subprocess.check_output(['docker','exec','rutting-validation-20261013','df','-Pk','/var/opt/mssql'],text=True)
    guest_free=int(guest.strip().splitlines()[-1].split()[3])*1024
    assert min(shutil.disk_usage(P).free,guest_free)>needed,'insufficient safe restore capacity'
    database=f'rutting_validation_{source}'
    cursor.execute('SELECT name FROM sys.databases WHERE name=%s',(database,));assert not cursor.fetchall()
    moves=[]
    for i,f in enumerate(files):
        logical=f['LogicalName'].replace("'","''")
        moves.append(f"MOVE N'{logical}' TO N'/var/opt/mssql/data/{source}_{i}.{'ldf' if f['Type']=='L' else 'mdf'}'")
    print('Restoring',source,'allocated GiB',round(sum(int(f['Size']) for f in files)/2**30,2),flush=True)
    cursor.execute(f"RESTORE DATABASE {database} FROM DISK=N'/audit_source/{source}.bak' WITH "+','.join(moves))
    while cursor.nextset():pass
    cursor.execute(f'USE {database}')
    cursor.execute('SELECT TABLE_NAME,COLUMN_NAME,DATA_TYPE,NUMERIC_PRECISION,NUMERIC_SCALE,ORDINAL_POSITION FROM INFORMATION_SCHEMA.COLUMNS');schema=cursor.fetchall()
    pd.DataFrame(schema).to_csv(P/f'{source.upper()}_SQL_SCHEMA.csv',index=False)
    tables={r['TABLE_NAME'] for r in schema};target=P/'extracts'/source.upper();target.mkdir(exist_ok=True)
    for table in sorted(tables):
        cols={r['COLUMN_NAME'] for r in schema if r['TABLE_NAME']==table}
        if not {'STATE_CODE','SHRP_ID'}.issubset(cols):continue
        ordered=sorted([r for r in schema if r['TABLE_NAME']==table],key=lambda r:r['ORDINAL_POSITION'])
        # FreeTDS may decode decimal(1,0) as Boolean: preserve exact SQL decimals as text.
        selected=','.join(f"CAST([{r['COLUMN_NAME']}] AS VARCHAR(80)) AS [{r['COLUMN_NAME']}]" if r['DATA_TYPE'] in ('numeric','decimal') else f"[{r['COLUMN_NAME']}]" for r in ordered)
        cursor.execute(f'SELECT {selected} FROM [{table}] WHERE STATE_CODE=%s AND SHRP_ID=%s',(50,'1002'));rows=cursor.fetchall()
        if rows:
            path=target/f'{table}.csv';pd.DataFrame(rows).to_csv(path,index=False)
            manifest.append(dict(source=source,table=table,rows=len(rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(table,len(rows),flush=True)
    cursor.execute('USE master');cursor.execute(f'DROP DATABASE {database}')
(P/'ADDITIONAL_SQL_EXTRACT_MANIFEST.json').write_text(json.dumps(manifest,indent=2));connection.close()
