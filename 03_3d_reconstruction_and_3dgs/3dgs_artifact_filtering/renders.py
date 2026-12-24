import struct
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw

C0=.28209479177387814
C1=.4886025119029199
def shade(ply,idx,d):
    x,y,z=d.T; xx,yy,zz=x*x,y*y,z*z
    B=np.column_stack((np.full(len(x),C0),-C1*y,C1*z,-C1*x,
        1.0925484305920792*x*y,-1.0925484305920792*y*z,.31539156525252005*(2*zz-xx-yy),
        -1.0925484305920792*x*z,.5462742152960396*(xx-yy),
        -.5900435899266435*y*(3*xx-yy),2.890611442640554*x*y*z,
        -.4570457994644658*y*(4*zz-xx-yy),.3731763325901154*z*(2*zz-3*xx-3*yy),
        -.4570457994644658*x*(4*zz-xx-yy),1.445305721320277*x*z*(xx-yy),
        -.5900435899266435*x*(xx-3*yy)))
    rgb=np.empty((len(idx),3))
    for c in range(3):
        col=.5+B[:,0]*ply[f'f_dc_{c}'][idx]
        for j in range(15): col+=B[:,j+1]*ply[f'f_rest_{15*c+j}'][idx]
        rgb[:,c]=np.maximum(0,col)
    return rgb

def projection(ply,p,cov,a,frame,eye,target,fov,W,H):
    forward=np.subtract(target,eye)
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,(0.,-1.,0.)); right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    camera=np.stack([right,down,forward])
    diff=p-eye
    q=diff@camera.T
    ix=np.flatnonzero(q[:,2]>.075)
    q=q[ix]
    c3=camera@cov[ix]@camera.T
    focal=.5*W/np.tan(np.deg2rad(fov)/2)
    z=q[:,2]
    xy=q[:,:2]/z[:,None]
    center=xy*focal+(np.array([W,H])-1)/2
    J=np.zeros((len(ix),2,3)); J[:,0,0]=J[:,1,1]=focal/z
    J[:,:,2]=-np.clip(xy,-1.30,1.30)*focal/z[:,None]
    c2=J@c3@J.swapaxes(1,2)
    c2[:,0,0]+=.3; c2[:,1,1]+=.3
    extent=3*np.sqrt(c2[:,(0,1),(0,1)])
    ok=np.all((center+extent>=0)&(center-extent<np.array([W,H])),axis=1)&(a[ix]>1/255)
    order=np.flatnonzero(ok)
    order=order[np.argsort(z[order],kind='stable')]
    ix=ix[order]; c2=c2[order]
    A,B,C=c2[:,0,0],c2[:,0,1],c2[:,1,1]
    inv=np.column_stack([C,-B,A])/(A*C-B*B)[:,None]
    posdir=diff[ix]@frame.T
    color=shade(ply,ix,posdir/np.linalg.norm(posdir,axis=1)[:,None])
    packed=np.column_stack([center[order],inv,extent[order],color,a[ix]]).astype('<f4')
    return ix,packed

def composite(idx,packed,selected,W,H,mode):
    if mode=='remove':
        keep=~selected[idx]; idx=idx[keep]; packed=packed[keep]
    elif mode=='debug':
        keep=selected[idx]; idx=idx[keep]; packed=packed[keep]
    packed=np.column_stack([packed,selected[idx]]).astype('<f4')
    inp=struct.pack('<iii',W,H,len(packed))+packed.tobytes()
    return np.frombuffer(subprocess.check_output(['./blend'],input=inp),dtype='<f4').reshape(H,W,5)

def pretty(x):
    return Image.fromarray(np.rint(np.clip(x[:,:,:3]+x[:,:,3:4]*.08,0,1)*255).astype('uint8'))

VIEWS = (
 ('Exterior',(-6.1,-3.65,-.6),(-.05,-.23,-1.37),68),
 ('West passage',(-2.07,-.06,-2.00),(-2.10,.07,.34),82),
 ('East passage',(1.17,-.04,-1.70),(1.09,.075,.55),80),
 ('Wall / floor',(1.92,-.14,2.73),(2.90,.32,1.27),76),
)
def render_all(ply,p,cov,repaired,a,frame,sel):
    W=344; H=212
    canvas=Image.new('RGB',(W*4,H*len(VIEWS)+24),'#202020')
    draw=ImageDraw.Draw(canvas)
    for j,text in enumerate(('Original','Remove','Directional shrink','Suspects only')):
        draw.text((j*W+8,5),text,fill='white')
    for i,(name,eye,target,fov) in enumerate(VIEWS):
        idx,packed=projection(ply,p,cov,a,frame,eye,target,fov,W,H)
        si,sp=projection(ply,p,repaired,a,frame,eye,target,fov,W,H)
        base=composite(idx,packed,sel,W,H,'full')
        rem=composite(idx,packed,sel,W,H,'remove')
        shrink=composite(si,sp,sel,W,H,'full')
        deb=composite(idx,packed,sel,W,H,'debug')
        for j,pix in enumerate((base,rem,shrink,deb)):
            canvas.paste(pretty(pix),(W*j,i*H+24))
        draw.text((6,i*H+28),name,fill='white',stroke_fill='black',stroke_width=2)
        visible=base[:,:,4]>.04
        background_solid=(rem[:,:,3]<.1)
        isolated_opacity=((base[:,:,3]<.1)&(rem[:,:,3]>.5))
        print(name, 'visible above 4%', round(visible.mean()*100,2),
              'baseline candidate opacity sum',round(base[:,:,4].sum(),1),
              'shrink candidate opacity sum',round(shrink[:,:,4].sum(),1),
              'candidate on retained solid',round((visible&background_solid).mean()*100,2),
              'opaque to >.50 transparent',round(isolated_opacity.mean()*100,2),
              flush=True)
    canvas.save('comparison.png')
