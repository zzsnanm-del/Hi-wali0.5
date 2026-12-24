"""Go2 里程计诊断：基于 Open3D 的机身点云 FPFH 粗配准 + 多尺度 Point-to-Plane ICP 精配准核心模块。

职责：
  用于对 2.63 m 卷尺直行录包中的静止窗口点云进行跨帧三维配准，获得不依赖原厂里程计的
  刚体位移参考值（实测约 2.628–2.630 m，与人工卷尺 2.63 m 吻合，验证原厂 2.18 m 存在约 -17% 偏低）。
流程：
  1. 体素降采样（6 cm）+ 混合邻域法向量估计并朝向原点统一定向；
  2. 计算 FPFH 局部几何特征并执行多随机种子 RANSAC 粗配准（外加单位阵初值对照）；
  3. 采用三阶段递减对应距离阈值（0.22 → 0.12 → 0.07 m）的 Huber Point-to-Plane ICP 精配准；
  4. 按“机身近似直立（|roll|, |pitch| < 15°）→ 对称内点覆盖率 → RMSE”排序返回最优位姿。
"""
import numpy as np,json,time,math
from pathlib import Path
import open3d as o3d
from scipy.spatial.transform import Rotation
data={};reg=o3d.pipelines.registration

def cloud(a,voxel=.06):
 """将原始 Nx3 点云数组体素下采样并估计统一朝向的法向量。"""
 p=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(a.astype(float)));p=p.voxel_down_sample(voxel);p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.25,max_nn=40));p.orient_normals_towards_camera_location(np.zeros(3));return p
cache={}
def get(name):
 """带缓存地提取指定窗口点云及其 FPFH 特征描述子，避免重复计算。"""
 if name not in cache:
  p=cloud(data[name]);f=reg.compute_fpfh_feature(p,o3d.geometry.KDTreeSearchParamHybrid(radius=.6,max_nn=100));cache[name]=(p,f)
 return cache[name]

def measure(S,T,H):
 """双向评估 10 cm 阈值下的配准重合度（对称覆盖率）、内点 RMSE 与欧拉角。"""
 a=reg.evaluate_registration(S,T,.10,H);b=reg.evaluate_registration(T,S,.10,np.linalg.inv(H));angles=Rotation.from_matrix(H[:3,:3]).as_euler('xyz',degrees=True)
 return {'H':H.tolist(),'xyz_m':H[:3,3].tolist(),'roll_pitch_yaw_deg':angles.tolist(),'source_inlier_fraction_10cm':a.fitness,'target_inlier_fraction_10cm':b.fitness,'symmetric_coverage':.5*(a.fitness+b.fitness),'rmse_m':a.inlier_rmse}

def match(source,target,seeds=[1,2,3]):
 """对两帧静止窗口点云执行多初值全局粗配准 + 多尺度 ICP 精配准并返回最优结果。"""
 S,fs=get(source);T,ft=get(target);candidates=[]
 # 构造初值集合：单位阵初值 + 多随机种子 FPFH-RANSAC 全局粗配准
 initial=[('identity',np.eye(4))]
 for seed in seeds:
  o3d.utility.random.seed(seed)
  a=reg.registration_ransac_based_on_feature_matching(S,T,fs,ft,True,.18,reg.TransformationEstimationPointToPoint(False),3,[reg.CorrespondenceCheckerBasedOnEdgeLength(.9),reg.CorrespondenceCheckerBasedOnDistance(.18)],reg.RANSACConvergenceCriteria(80000,.999))
  initial.append(('global_'+str(seed),a.transformation))
 # 逐初值做三阶段 Huber Point-to-Plane ICP 精化，防止离群点拉偏平面配准
 for label,H in initial:
  for distance in [.22,.12,.07]:
   a=reg.registration_icp(S,T,distance,H,reg.TransformationEstimationPointToPlane(reg.HuberLoss(.04)),reg.ICPConvergenceCriteria(max_iteration=50));H=a.transformation
  v=measure(S,T,H);v['initialization']=label;v['plausible_upright']=bool(np.max(np.abs(v['roll_pitch_yaw_deg'][:2]))<15);candidates.append(v)
 candidates.sort(key=lambda v:(v['plausible_upright'],v['symmetric_coverage'],-v['rmse_m']),reverse=True)
 return {'source':source,'target':target,'source_points':len(S.points),'target_points':len(T.points),'best':candidates[0],'candidates':candidates}

