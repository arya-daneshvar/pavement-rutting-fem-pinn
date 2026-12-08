"""Animate frozen bounded-FEM rut predictions against dated field surveys."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
import matplotlib

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
W,H,S=1440,1080,2
BG='#edf2f6';CARD='#ffffff';INK='#182c3a';MUTED='#60717d'
TEAL='#007f91';RED='#c34b39';BLUE='#226bad';GRID='#dce4ea'
FONTDIR=Path(matplotlib.get_data_path())/'fonts/ttf'
def font(size,bold=False):return ImageFont.truetype(str(FONTDIR/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),round(size*S))
FONTS={}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def date_label(date):return pd.Timestamp(date).strftime('%d %b %Y').lstrip('0')

def main():
 OUT.mkdir(exist_ok=True)
 model_file=ROOT/'model_002/MONTHLY_PROGRESSION.csv'
 pair_file=ROOT/'evaluation_002/PAIRED_PREDICTIONS.csv'
 param_file=ROOT/'model_002/PARAMETERS.csv'
 freeze=json.loads((ROOT/'model_002/FREEZE.json').read_text())
 for p in [model_file,param_file]:assert digest(p)==freeze['files'][str(p.relative_to(ROOT))]
 monthly=pd.read_csv(model_file,parse_dates=['date'])
 paired=pd.read_csv(pair_file,parse_dates=['date']).query("model=='FEM_bounded_last_anchor'").sort_values(['section','date'])
 params=pd.read_csv(param_file,parse_dates=['origin_date']).set_index('section')
 result=json.loads((ROOT/'evaluation_002/RESULT.json').read_text())
 rmse=float(np.sqrt(np.mean((paired.y_pred_mm-paired.y_mm)**2)))
 assert len(paired)==18
 recorded=next(r['RMSE_mm'] for r in result['metrics'] if r['model']=='FEM_bounded_last_anchor')
 assert abs(rmse-recorded)<1e-12
 for s,b in paired.groupby('section'):
  curve=monthly[monthly.section==s].sort_values('date')
  ticks=curve.date.to_numpy(dtype='datetime64[ns]').astype('int64')
  for row in b.itertuples():
   assert abs(np.interp(row.date.value,ticks,curve.y_mm)-row.y_pred_mm)<1e-10
 sections=sorted(paired.section.unique(),key=lambda s:int(s.split('-')[0]))
 start=params.origin_date.min();end=paired.date.max();span=(end-start).total_seconds()
 keydates=sorted(paired.date.unique())
 # Continuous time uses only the saved monthly model curve. Observed values
 # are never interpolated; an error is always paired at its actual survey.
 dates=sorted(set([start,end]+[start+pd.Timedelta(seconds=span*v) for v in np.linspace(0,1,92)]+[pd.Timestamp(d) for d in keydates]))
 frames=[];durations=[];posters={}

 def frame(date):
  canvas=Image.new('RGB',(W*S,H*S),BG);d=ImageDraw.Draw(canvas)
  def tx(x,y,t,size=20,fill=INK,bold=False,anchor=None):
   key=size,bold
   if key not in FONTS:FONTS[key]=font(size,bold)
   d.text((round(x*S),round(y*S)),str(t),font=FONTS[key],fill=fill,anchor=anchor)
  def line(points,color=GRID,width=1):d.line([(round(x*S),round(y*S)) for x,y in points],fill=color,width=max(1,round(width*S)))
  def rect(box,fill,outline=None,radius=0,width=1):
   b=tuple(round(v*S) for v in box)
   if radius:d.rounded_rectangle(b,radius=round(radius*S),fill=fill,outline=outline,width=round(width*S))
   else:d.rectangle(b,fill=fill,outline=outline,width=round(width*S))
  def dot(x,y,color,r=5,hollow=False):
   d.ellipse(tuple(round(v*S) for v in [x-r,y-r,x+r,y+r]),fill=CARD if hollow else color,outline=color,width=round(2*S))
  tx(32,23,'Model vs field measurements',34,bold=True)
  tx(32,72,'MnROAD rut progression  |  bounded FEM  |  four sections',20,fill=MUTED)
  tx(W-34,31,date_label(date),27,bold=True,anchor='rt')
  progress=(date-start).total_seconds()/span
  rect((33,111,W-33,117),GRID,radius=3);rect((33,111,33+(W-66)*max(progress,.002),117),TEAL,radius=3)
  line([(37,140),(75,140)],TEAL,4);tx(87,126,'Model',19)
  dot(227,140,INK,5,True);tx(242,126,'Measured survey',19)
  line([(485,140),(485,151)],RED,3);tx(502,126,'Error = model - measured',19)
  seen=paired[paired.date<=date]
  label=f'{len(seen)} / 18 later surveys'
  if len(seen):label+=f'  |  RMSE {np.sqrt(np.mean((seen.y_pred_mm-seen.y_mm)**2)):.2f} mm'
  else:label+='  |  starting observation is an anchor'
  tx(W-34,130,label,18,fill=MUTED,anchor='rt')

  for i,s in enumerate(sections):
   left=28+(i%2)*704;top=176+(i//2)*380;cw,ch=680,358
   rect((left,top,left+cw,top+ch),CARD,radius=15)
   tx(left+20,top+14,'Cell '+s.split('-')[0],25,bold=True)
   obs=paired[paired.section==s];data=monthly[monthly.section==s].sort_values('date');origin=params.loc[s];lastdate=obs.date.max();stop=min(date,lastdate)
   ended=date>lastdate
   tx(left+cw-19,top+22,'Record ended '+date_label(lastdate) if ended else 'Rut depth in mm',16,fill=MUTED,anchor='rt')
   x0,x1=left+50,left+403;y0,y1=top+70,top+268
   def xx(t):return x0+(pd.Timestamp(t)-start).total_seconds()/span*(x1-x0)
   def yy(v):return y1-float(v)/8*(y1-y0)
   for tick in [0,2,4,6,8]:
    line([(x0,yy(tick)),(x1,yy(tick))],GRID,1);tx(x0-10,yy(tick),str(tick),15,fill=MUTED,anchor='rm')
   for t in pd.to_datetime(['1997-01-01','1998-01-01','1999-01-01']):
    line([(xx(t),y0),(xx(t),y1)],GRID,1);tx(xx(t),y1+10,str(t.year),15,fill=MUTED,anchor='mt')
   if ended:
    rect((xx(lastdate),y0,x1,y1),'#f3f5f7')
    tx((xx(lastdate)+x1)/2,y0+12,'no later',13,fill=MUTED,anchor='mt');tx((xx(lastdate)+x1)/2,y0+31,'data',13,fill=MUTED,anchor='mt')
   times=data.date.to_numpy(dtype='datetime64[ns]').astype('int64');values=data.y_mm.to_numpy()
   active=data[data.date<=stop]
   curve=[(xx(r.date),yy(r.y_mm)) for r in active.itertuples()]
   current=float(np.interp(pd.Timestamp(stop).value,times,values));curve.append((xx(stop),yy(current)))
   if len(curve)>1:line(curve,TEAL,3)
   dot(xx(stop),yy(current),TEAL,4)
   # Origin is a known observation, visibly separate from later evaluation.
   dot(xx(origin.origin_date),yy(origin.origin_y_mm),'#8c9aa4',4)
   available=obs[obs.date<=date]
   for r in available.itertuples():
    color=RED if r.error_mm>0 else BLUE
    line([(xx(r.date),yy(r.y_mm)),(xx(r.date),yy(r.y_pred_mm))],color,2)
    dot(xx(r.date),yy(r.y_mm),INK,5,True)
   right=left+431
   if len(available):
    row=available.iloc[-1];measured=float(row.y_mm);predicted=float(row.y_pred_mm);error=predicted-measured
    tx(right,top+68,'Last paired survey',16,fill=MUTED)
    tx(right,top+94,date_label(row.date),18,bold=True)
   else:
    measured=float(origin.origin_y_mm);predicted=measured;error=0.
    tx(right,top+68,'Starting observation',16,fill=MUTED)
    tx(right,top+94,date_label(origin.origin_date),18,bold=True)
   tx(right,top+130,f'Field   {measured:.2f} mm',21,bold=True)
   tx(right,top+163,f'Model  {predicted:.2f} mm',21,fill=TEAL,bold=True)
   color=RED if error>0 else BLUE if error<0 else MUTED
   tx(right,top+204,f'{error:+.2f} mm',27,fill=color,bold=True)
   gx0,gx1=right+7,left+cw-27;gy=top+264;middle=(gx0+gx1)/2
   rect((gx0,gy-6,gx1,gy+6),'#e9eef2',radius=3)
   endx=middle+error/.8*(gx1-gx0)/2
   if abs(error)>1e-10:rect((min(middle,endx),gy-6,max(middle,endx),gy+6),color,radius=2)
   line([(middle,gy-11),(middle,gy+11)],MUTED,1)
   for px,value in [(gx0,'-0.8'),(middle,'0'),(gx1,'+0.8')]:tx(px,gy+14,value,12,fill=MUTED,anchor='mt')
   if not len(available):note='Same start used for model and field'
   else:note='Model lower than measured' if error<0 else 'Model higher than measured' if error>0 else 'Model matches measured'
   tx(left+20,top+318,note,17,fill=color if len(available) else MUTED)
   if ended:tx(left+cw-20,top+319,'Final survey held on screen',14,fill=MUTED,anchor='rt')

  tx(34,950,'Each error uses the model and measurement at the SAME survey date.',19,bold=True)
  tx(34,982,'Measurements are shown only on survey dates. Right-hand bars magnify errors; they are not road profiles.',17,fill=MUTED)
  tx(34,1011,'Target: max(mean left rut, mean right rut), two fixed stations. Bounded model uses a 5% strain screen.',17,fill=MUTED)
  tx(34,1040,'Retrospective and survey anchored. Internal mechanical qualification remains unresolved.',17,fill=MUTED)
  return canvas.resize((W,H),Image.Resampling.LANCZOS)

 for date in dates:
  img=frame(date);frames.append(img)
  duration=80
  if date==start:duration=1200
  elif date==end:duration=2600
  elif any(date==pd.Timestamp(k) for k in keydates):duration=950
  durations.append(duration)
  if date==start:posters['start']=img
  if date==pd.Timestamp(keydates[0]):posters['first_survey']=img
  if date==pd.Timestamp('1998-07-08'):posters['last_common_survey']=img
  if date==end:posters['final']=img
 # A shared palette avoids distracting color flicker and keeps the GIF small.
 palette=posters['final'].quantize(colors=256,method=Image.Quantize.MEDIANCUT)
 quantized=[im.quantize(palette=palette,dither=Image.Dither.NONE) for im in frames]
 output=OUT/'MODEL_VS_FIELD.gif'
 quantized[0].save(output,save_all=True,append_images=quantized[1:],duration=durations,loop=0,optimize=True,disposal=1)
 for key,img in posters.items():img.save(OUT/f'preview_{key}.png')
 sheet=Image.new('RGB',(1440,1080),BG)
 for i,key in enumerate(['start','first_survey','last_common_survey','final']):
  sheet.paste(posters[key].resize((720,540),Image.Resampling.LANCZOS),((i%2)*720,(i//2)*540))
 sheet.save(OUT/'CONTACT_SHEET.png')
 with Image.open(output) as gif:
  count=gif.n_frames;total=0
  for j in range(count):gif.seek(j);total+=gif.info.get('duration',0)
  assert gif.size==(W,H) and count>=90 and total>=14000
 (OUT/'ANIMATION_INFO.json').write_text(json.dumps(dict(file=output.name,frames=count,duration_ms=total,dimensions=[W,H],model='model_002; bounded and last-survey anchored',paired_later_surveys=18,RMSE_mm=rmse,field_values_interpolated=False,between_survey_error='last paired survey is retained and labeled; error is never calculated against an invented current measurement',sources={str(p.relative_to(ROOT)):digest(p) for p in [model_file,pair_file,param_file]}),indent=2))
 print(json.dumps(dict(output=str(output),frames=count,seconds=total/1000,bytes=output.stat().st_size)))

if __name__=='__main__':main()
