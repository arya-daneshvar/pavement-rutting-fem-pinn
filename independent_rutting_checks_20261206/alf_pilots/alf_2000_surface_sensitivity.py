from run_alf_pilots import *
s=read('fhwa_2000_58C_raw.csv')
d={(r['site'],int(r['passes'])):r for r in s}
for horizon, omit_inconsistent in ((1000,False),(5000,False),(5000,True),(10000,False)):
    rows=[]
    for site in sorted({r['site'] for r in s}):
        e0,e1,e2=[d.get((site,n)) for n in (100,500,horizon)]
        if any(not z or not z['total_raw_mm'] for z in (e0,e1,e2)) or not e1['asphalt_raw_mm'] or not e2['asphalt_raw_mm']:continue
        t100,t500,tH=[float(e['total_raw_mm']) for e in (e0,e1,e2)]
        a500,aH=[float(e['asphalt_raw_mm']) for e in (e1,e2)]
        if omit_inconsistent and aH>tH:continue
        rows.append(dict(family=e2['binder_family'],t100=t100,t500=t500,tH=tH,a500=a500,aH=aH))
    out=[]
    for g in sorted({r['family'] for r in rows}):
        tr=[r for r in rows if r['family']!=g];te=[r for r in rows if r['family']==g]
        ff=lambda f:family_balanced_mean(tr,f)
        m1=ff(lambda x:math.log(x['t500']));m2=ff(lambda x:math.log(x['t500']/x['t100']))
        s1=math.sqrt(ff(lambda x:(math.log(x['t500'])-m1)**2));s2=math.sqrt(ff(lambda x:(math.log(x['t500']/x['t100'])-m2)**2))
        X=lambda x:[1.,(math.log(x['t500'])-m1)/s1,(math.log(x['t500']/x['t100'])-m2)/s2]
        def ridge(y):
            a=[[ff(lambda v:X(v)[i]*X(v)[j])+(.5 if i and i==j else 0.)for j in range(3)]for i in range(3)]
            b=[ff(lambda v:X(v)[i]*y(v)) for i in range(3)]
            coeff=solve(a,b)
            return lambda x:sum(c*z for c,z in zip(coeff,X(x)))
        share=ridge(lambda v:math.log(v['aH']/v['tH']))
        ratio=ridge(lambda v:math.log(v['tH']/v['t500']))
        out.append([mean((pr(v)-v['aH'])**2 for v in te) for pr in [
            lambda x:x['t500']*math.exp(ratio(x)+share(x)),
            lambda x:x['a500']*math.exp(ratio(x)),
        ]])
    print(horizon,len(rows),omit_inconsistent,[round(math.sqrt(mean(x[i] for x in out)),3) for i in (0,1)])
