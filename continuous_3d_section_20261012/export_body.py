from pathlib import Path
import json,os,sys
os.environ['MPLCONFIGDIR']='/private/tmp/section-3d-mpl'
import numpy as np,pandas as pd
from solver import Mesh
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
P=Path(__file__).resolve().parent;R=P.parent;O=P/'run_004';c=json.loads((P/'PROTOCOL.json').read_text());data=np.load(O/'TRAINING_DATA.npz');d=pd.read_parquet(R/c['source'],filters=[('section_id','==',c['section']),('SURVEY_DATE','==',pd.Timestamp(c['dates'][0])),('STATION','==',c['station_train'][0])],columns=['x_m']);native=np.sort(d.x_m.unique());m=Mesh(*c['geometry']['mesh_levels'][2],data['x_m'],data['stations'],data['profiles_mm'][0],native);state=np.load(O/'PRIMARY_FINE_STATE_SURVEY4.npz');relative=state['u']-state['u_reference'];coords=m.nodes+relative.reshape(-1,3);np.savez_compressed(O/'CONTINUOUS_FINE_MESH.npz',nodes_m=m.nodes,elements=m.e,layer_index=m.layers,gauss_nominal_xyz_m=m.qcoords,gauss_weights_m3=m.w,top_nodes=m.top,bottom_nodes=m.bottom,deformed_relative_nodes_m=coords,x_grid=m.x,y_grid=m.y,z_grid=m.z)
fig=plt.figure(figsize=(12,5));ax=fig.add_axes([.0,.18,1,.7],projection='3d');patches=[];colors=[]
for i,e in enumerate(m.e):
 p=coords[e];p=p[:,[1,0,2]];p[:,2]*=-1
 if i<m.nx*m.ny:patches.append(p[[0,1,2,3]]);colors.append('#535d6b')
 if i%(m.nx*m.ny)<m.nx:patches.append(p[[0,1,5,4]]);colors.append(['#6e7784','#ceb48e','#af8968'][m.layers[i]])
 if i%m.nx==0:patches.append(p[[0,3,7,4]]);colors.append(['#6e7784','#ceb48e','#af8968'][m.layers[i]])
ax.add_collection3d(Poly3DCollection(patches,facecolors=colors,edgecolors='#555',linewidth=.15,alpha=.95))
for s in sorted(c['station_train']+c['station_withheld']):
 x=np.linspace(-1.828995,1.828995,31);top=m.initial(x,[s])[0]+1000*m.surface(relative,x,[s])[0];color='#2994c9' if s in c['station_train'] else '#e87b28';ax.plot(np.full(len(x),s),x,-top*.001+.25,color=color,lw=2)
ax.set(xlim=(0,152.4),ylim=(-4,4),zlim=(-4.05,.4),xlabel='Along section (m)',ylabel='Across model (m)',zlabel='Elevation / depth (m)',title='One continuous3D body:17,280 HEX8 elements;59,241 displacement DOF\nBlue = six fitting stations; orange = five withheld stations | diagnostic mesh');ax.set_axis_off();strip=fig.add_axes([.12,.09,.75,.10]);strip.set_xlim(-2,154);strip.set_ylim(0,1);strip.set_yticks([]);strip.set_xlabel('Longitudinal station (m); body dimensions 152.4 × 8 × 4 m');strip.set_xticks([0,30.5,61,91.4,121.9,152.4]);strip.plot([0,152.4],[.5,.5],color='gray');
for st in c['station_train']:strip.plot(st,.5,'o',color='#2994c9',ms=7)
for st in c['station_withheld']:strip.plot(st,.5,'o',color='#e87b28',ms=7)
ax.set_xticks([0,30,60,90,120,152.4]);ax.set_yticks([-4,0,4]);ax.set_zticks([-4,-2,0]);ax.tick_params(labelsize=8,pad=1);ax.set_zlabel('Elevation (m)',labelpad=6);ax.set_box_aspect((5,1,1));ax.view_init(elev=28,azim=-63);fig.savefig(O/'CONTINUOUS_3D_BODY_REVIEW.png',dpi=180);plt.close(fig)
# Make vertical exaggeration explicit on the detailed surface plot.
xx,yy=np.meshgrid(m.x,m.y);surface=m.initial_surface_mm+1000*relative[3*m.top+2].reshape(m.ny+1,m.nx+1);fig=plt.figure(figsize=(11,5),layout='constrained');ax=fig.add_subplot(111,projection='3d');ax.plot_surface(yy,xx,-surface,cmap='viridis',linewidth=.15,edgecolor='#777',alpha=.9);ax.set(xlabel='Along section (m)',ylabel='Across model (m)',zlabel='Elevation (mm)',title='Computed 1996 surface | relative to initial equilibrium\nVertical relief visually exaggerated; diagnostic result (convergence not passed)');fig.savefig(O/'CONTINUOUS_3D_SURFACE_LABELED.png',dpi=170)
print('Fine connected mesh exported; corrected labeled views saved')
