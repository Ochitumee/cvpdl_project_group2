"""Place a 2D Doppler recording inside the 3D recording of the same patient (no tracked positions exist in the data).

Rigid search: the plane through the 3D volumes that best matches the 2D B-mode images, using all heartbeat phases
at once (normalized cross-correlation, ECG phase). No outlines are used. Writes <model>/align.json and a check image.

  python tools/align_doppler.py <3D recording.zarr> <Doppler recording.zarr> data/mp/<id> output/4d_<id>   (EchoXFlow environment)
"""
import json,sys,numpy as np,zarr
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.optimize import minimize
g3,g=(zarr.open(x,mode="r") for x in sys.argv[1:3]); data,out=sys.argv[3:5]; sys.argv[1]=out+"/align_check.png"
sec={s["semantic_id"]:s for s in dict(g.attrs)["recording_manifest"]["sectors"]}; b=sec["bmode"]["geometry"]
B=np.asarray(g["data/2d_brightness_mode"]).astype(float); tb=np.asarray(g["timestamps/2d_brightness_mode"]); q=np.asarray(g["timestamps/ecg_qrs_trigger_times"])
D=np.load(data+"/volumes.npz"); meta=json.load(open(data+"/meta.json")); V=D["vol"].astype(float); M=D["mask"]; T,X,Y,Z=V.shape; sp=meta["spacing_mm"]
if meta.get("phase"): ph3=np.array(meta["phase"])          # chamber_to_volumes.py
else:
    t3=np.asarray(g3["timestamps/3d_brightness_mode"])[meta["frames"]]; q3=np.asarray(g3["timestamps/ecg_qrs_trigger_times"]); h=np.abs(q3-t3[0]).argmin()
    ph3=(t3-q3[h])/(q3[h+1]-q3[h])
st=2.0; u,v=np.meshgrid(np.arange(-70,71,st),np.arange(15,130,st)); r=np.hypot(u,v); th=np.arctan2(u,v)
def two(I):
    n,m=I.shape; i=(r/1000-b["depth_start_m"])/(b["depth_end_m"]-b["depth_start_m"])*(n-1); j=(th+b["width_rad"]/2)/b["width_rad"]*(m-1); return map_coordinates(I,[i,j],order=1,cval=np.nan)
I2,I3=[],[]
for k in range(len(tb)):
    h=np.searchsorted(q,tb[k])-1
    if 0<=h<len(q)-1:
        p=(tb[k]-q[h])/(q[h+1]-q[h]); a=two(gaussian_filter(B[k],(4,1))); I2.append(a); I3.append(int(np.abs(ph3-p).argmin()))
G=[gaussian_filter(x,1.2) for x in V]; ins=[x>0 for x in V]
print(len(I2),"2D images matched to 3D frames",I3)
c=np.array([X/2,0,Z/2])
def plane(p):
    az,ti,ro,dx,dy,dz=p; ca,sa=np.cos(az),np.sin(az); ex=np.array([ca,0,sa]); n=np.array([-sa,0,ca]); d=np.array([0,1.,0])
    d2=d*np.cos(ti)+n*np.sin(ti); e2=ex*np.cos(ro)+d2*np.sin(ro); d3=d2*np.cos(ro)-ex*np.sin(ro)
    return c+(np.array([dx,dy,dz])+u[...,None]*e2+v[...,None]*d3)/sp
def ncc(p,idx):
    P=plane(p).transpose(2,0,1); s=0
    for i in idx:
        w=map_coordinates(G[I3[i]],P,order=1,cval=0); m=(map_coordinates(ins[I3[i]].astype(float),P,order=0)>0)&np.isfinite(I2[i])
        if m.sum()<900: return -1
        x=w[m]-w[m].mean(); y=I2[i][m]-I2[i][m].mean(); s+=(x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()+1e-9)
    return s/len(idx)
few=list(range(0,len(I2),4)); C=[]
for az in np.deg2rad(np.arange(0,360,10)):
    for ti in np.deg2rad([-15,0,15]):
        for ro in np.deg2rad([-20,0,20]): C.append((ncc((az,ti,ro,0,0,0),few),az,ti,ro))
C.sort(reverse=True); print("coarse top",[(round(x[0],3),*np.rad2deg(x[1:]).round()) for x in C[:8]])
def f(z,idx): return -ncc((z[0]/10,z[1]/10,z[2]/10,z[3]*2,z[4]*2,z[5]*2),idx)
F=[]
for x in C[:14]:
    o=minimize(f,[x[1]*10,x[2]*10,x[3]*10,0,0,0],args=(few,),method="Powell",options=dict(maxiter=6,xtol=.02,ftol=1e-4)); F.append((-o.fun,o.x))
F.sort(key=lambda x:-x[0])
full=list(range(len(I2)))
for s,z in F[:8]: print("refined",round(s,3),"all",round(-f(z,full),3),"az/tilt/roll",np.rad2deg(z[:3]/10).round(1),"shift mm",(z[3:]*2).round(1))
z=F[0][1]; p=[z[0]/10,z[1]/10,z[2]/10,z[3]*2,z[4]*2,z[5]*2]
json.dump(dict(p=[float(x) for x in p],score=float(F[0][0]),phase3d=ph3.tolist(),doppler=sys.argv[2]),open(out+"/align.json","w"),indent=1)
from PIL import Image
P=plane(p).transpose(2,0,1); rows=[]
for i in full[::max(1,len(full)//6)][:6]:
    a=np.nan_to_num(I2[i]); w=map_coordinates(G[I3[i]],P,order=1,cval=0); l=map_coordinates(M[I3[i]].astype(float),P,order=1)>.5; e=l^(gaussian_filter(l.astype(float),1)>.75)
    n=lambda x:np.clip(x/np.percentile(x,99.3)*255,0,255); col=[np.repeat(n(x)[...,None],3,2) for x in (a,w)]
    for k in col: k[e]=[255,220,0]
    rows.append(np.concatenate(col,0))
O=Image.fromarray(np.concatenate(rows,1).astype(np.uint8)); O.resize((O.width*4,O.height*4)).save(sys.argv[1])
