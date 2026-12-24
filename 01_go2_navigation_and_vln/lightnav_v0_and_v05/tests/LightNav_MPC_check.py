"""只在本地调用 LightNav MPC 数学求解器。无 ROS、网络及硬件操作。"""
from pathlib import Path
import sys,os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
sys.path.insert(0,str(Path.home()/'LightNav-0/robot_deploy/src/vln_mpc/vln_mpc'))
from mpc import MPCController,build_pose_aligned_reference
from geometry import TimedPose,project_body_to_odom,project_odom_to_local
q=(10.,10.,1.)
ctrl=MPCController(horizon=5,dt_s=.1,w_max=.5,a_max_v=.5,a_max_w=1.,q_weights=q,r_weights=(.1,.1))
p=np.zeros(3)
def solve(points,prev=(0.,0.)):
 ref=build_pose_aligned_reference(points,p,horizon=5,weights=q)
 u,pred=ctrl.solve(p,ref,prev,.4)
 return ref,u,pred
def summary(name,points,prev=(0.,0.)):
 ref,u,pred=solve(points,prev)
 print(name,"首参考位姿",ref[0],"末参考位姿",ref[-1],"首速度",np.round(u,5),"预测末位姿",pred[-1])
 return pred
np.set_printoptions(precision=6,suppress=True)
i=np.arange(1,11,dtype=float)
z=np.zeros_like(i)
for name,x,y in [('直走',.04*i,z),('纯左移',z,.02*i),('前左斜行',.03*i,.02*i),('前右斜行',.03*i,-.02*i),('稀疏直行',.10*i,z)]:
 summary(name,np.column_stack([x,y,z]))
summary('左偏10cm且已有前速',np.column_stack([.04*i,z+.1,z]),(.4,0.))
capture=TimedPose(0,1.,.4,np.pi/2)
cur=TimedPose(1,1.,.5,np.pi/2)
world=project_body_to_odom([(.3,.1,.2)],capture)
now=project_odom_to_local(world,cur)
assert np.allclose(now,[(.2,.1,.2)])
print("已转向90度的拍照帧→前移10cm后重投影通过",np.array(now))
# 单独构造一个从静止可达的平滑横移，第一点为起点。平移加速度上限取 0.5 m/s²。
# 每周期 0.1s，假想全向模型的 vy 为 .03、.06、.09、.12、.12 m/s。
offset=np.r_[0.,.1*np.cumsum([.03,.06,.09,.12,.12,.12,.12,.12,.12])]
summary('可达性对照，首点为起点', np.column_stack([z,offset,z]))
# 初始 10cm 横向偏差，理想执行，无推理噪声、无网络延迟。连续重复求解。
# 维持目标路径 y=0.1m、yaw=0rad；固定全局点列，0.04m 间距。
line=np.array([[.04*k,.1,0.] for k in range(101)])
state=p.copy()
prev=(.4,0.)
print('固定直线闭环，起步已有0.4m/s前速，目标 y=0.1m')
for k in range(50):
    origin=TimedPose(k,*state)
    local=np.asarray(project_odom_to_local(line,origin))
    ref,prev,pred=solve(local,prev)
    v,w=prev
    state+=.1*np.array([v*np.cos(state[2]),v*np.sin(state[2]),w])
    if k+1 in [5,10,20,30,40,50]:
        print(f't={.1*(k+1):.1f}s  横向残差={(.1-state[1])*100:.2f} cm  yaw={np.degrees(state[2]):.2f}°')
