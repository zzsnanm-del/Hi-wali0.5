"""HOV-SG 跨区域导航图 Go2 机器人高度修正与安全拓扑修复脚本。

问题根因：
  原版 HOV-SG 按 0.20–1.50 m 高度投影障碍并仅保留单一最大连通分量，导致四足机器人（高度约 0.4 m）
  在双区域走廊入口处被高处结构错误截断，B 区仅余 3 个孤立导航节点。
修复步骤：
  1. 依据相机相对机身外参（T_base_cam）将历史光学相机位姿反算为真实机身轨迹，补充已观测可通行区；
  2. 按 Go2 机身高度窗口（0.12–0.55 m）与水平净空半径（0.26 m）重建自由空间与障碍栅格；
  3. 重建 Voronoi 稠密导航图并逐边做 2 cm 步长安全净空校验；
  4. 稀疏化（0.4 m 采样）后检测“切角直线弦”是否穿越禁行区，若不安全则自动回填原稠密安全折线；
  5. 断言新图覆盖 A/B 两区且所有边通过安全校验（实测 B 区节点由 3 扩增至 899，全图 1,724 节点）。
"""
import os,json,shutil,time
from pathlib import Path
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np,cv2,open3d as o3d,networkx as nx
from scipy.spatial import cKDTree
from scipy.ndimage import binary_opening
from hovsg.graph.navigation_graph import NavigationGraph
ROOT=Path('/task');source=Path(json.load(open(ROOT/'state/active-graph.json'))['path']);dest=ROOT/'maps/library'/(source.name+'-go2-nav-v2')
assert source.is_relative_to(ROOT/'maps/library') and not dest.exists()
profile=dict(obstacle_min_height=.12,obstacle_max_height=.55,clearance_radius=.26,cell_size=.03)
cloud=o3d.io.read_point_cloud(str(source/'graph/floors/0.ply'));p=np.asarray(cloud.points);origin=p.min(0);floor=json.load(open(source/'graph/floors/0.json'))['floor_zero_level'];profile['floor_zero_level']=floor
meta=json.load(open(source/'map-info.json'));support=cv2.imread(str(source/'graph/nav_graph/floor_region.png'),0)>0;shape=support.shape
# Reconstruct base positions from saved optical camera poses, rather than treating
# the camera's 0.30 m forward offset as the path of the robot body.
robot=json.load(open(ROOT/'config/active-robot.json'));robot=json.load(open(ROOT/robot['scene']/'manifest.json'))['robot'];bc=np.eye(4);bc[:3,:3]=robot['camera_optical_rotation_base'];bc[:3,3]=robot['camera_position_base'];inverse=np.linalg.inv(bc)
M=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1.]])
poses=[]
for f in sorted((ROOT/'data/val'/meta['scene']/'pose').glob('*.txt')):
 cam=M.T@np.loadtxt(f).reshape(4,4)@np.diag([1.,-1.,-1.,1.]);poses.append((cam@inverse)[:3,3])
poses=np.asarray(poses);cells=np.rint(np.c_[-poses[:,1]-origin[2],poses[:,0]-origin[0]]/.03).astype(int)
for row,col in cells:
 if 0<=row<shape[0] and 0<=col<shape[1]:cv2.circle(support.view(np.uint8),(int(col),int(row)),10,1,-1)
mask=(p[:,1]>floor+profile['obstacle_min_height'])&(p[:,1]<floor+profile['obstacle_max_height']);obs=p[mask][:,[0,2]];tree=cKDTree(obs)
rows,cols=np.where(support);queries=np.c_[origin[0]+cols*.03,origin[2]+rows*.03];clearance=tree.query(queries,workers=4)[0]
free=np.zeros(shape,bool);free[rows,cols]=clearance>=profile['clearance_radius']+.01;free=binary_opening(free,iterations=1)
n,labels,stats,_=cv2.connectedComponentsWithStats(free.astype(np.uint8),8)
# Keep observed components instead of selecting one largest component globally.
keep=np.flatnonzero(stats[:,4]>=100);keep=keep[keep!=0];free=np.isin(labels,keep)
world_x=origin[0]+np.indices(shape)[1]*.03
assert any(np.any((labels==k)&(world_x<4.4)) and np.any((labels==k)&(world_x>9.6)) for k in keep), 'No conservative cross-zone component; do not activate'
shutil.copytree(source/'graph',dest/'graph');shutil.copy2(source/'full_pcd.ply',dest/'full_pcd.ply')
navdir=dest/'graph/nav_graph';cv2.imwrite(str(navdir/'floor_free_main.png'),free.astype(np.uint8)*255);cv2.imwrite(str(navdir/'floor_free.png'),free.astype(np.uint8)*255)
obstacle_grid=np.zeros(shape,np.uint8);ij=np.floor((obs-origin[[0,2]])/.03).astype(int);obstacle_grid[ij[:,1],ij[:,0]]=255;cv2.imwrite(str(navdir/'floor_obstacles.png'),obstacle_grid)
ng=NavigationGraph(cloud,cell_size=.03);rgb=cv2.cvtColor(cv2.imread(str(source/'graph/nav_graph/top_down_rgb.png')),cv2.COLOR_BGR2RGB)
dense=ng.get_voronoi_graph(free.astype(np.uint8),rgb,str(navdir),0)
def safe_edge(graph,a,b):
 pa=np.asarray(graph.nodes[a]['pos']);pb=np.asarray(graph.nodes[b]['pos']);count=max(2,int(np.ceil(np.linalg.norm(pb[[0,2]]-pa[[0,2]])/.02))+1);xy=np.linspace(pa[[0,2]],pb[[0,2]],count)
 ij=np.floor((xy-origin[[0,2]])/.03).astype(int)
 if (ij<0).any() or (ij[:,0]>=shape[1]).any() or (ij[:,1]>=shape[0]).any():return False
 return bool(free[ij[:,1],ij[:,0]].all() and tree.query(xy)[0].min()>=profile['clearance_radius'])
removed=0
for a,b in list(dense.edges):
 if not safe_edge(dense,a,b):dense.remove_edge(a,b);removed+=1
print('Dense safe graph',dense.number_of_nodes(),dense.number_of_edges(),flush=True)
sparse=ng.sparsify_graph(dense,resampling_dist=.4);restored=0
# Native sparsification can replace a curved route by a straight chord. Keep the
# original safe path if that chord crosses a forbidden cell.
for a,b in list(sparse.edges):
 if not safe_edge(sparse,a,b):
  path=nx.shortest_path(dense,a,b,weight='dist');sparse.remove_edge(a,b)
  for u,v in zip(path,path[1:]):
   sparse.add_node(u,**dense.nodes[u]);sparse.add_node(v,**dense.nodes[v]);sparse.add_edge(u,v,**dense.edges[u,v])
  restored+=1
sparse.remove_nodes_from(list(nx.isolates(sparse)))
positions={n:np.asarray(sparse.nodes[n]['pos'])[[0,2]]*np.array([1,-1]) for n in sparse}
components=list(nx.connected_components(sparse));assert any(any(positions[n][0]<4.4 for n in c) and any(positions[n][0]>9.6 for n in c) for c in components), 'Safe graph does not connect both zones'
assert all(safe_edge(sparse,a,b) for a,b in sparse.edges)
NavigationGraph.save_voronoi_graph(sparse,str(navdir),'global_nav_graph');NavigationGraph.save_voronoi_graph(sparse,str(navdir),'sparse_voronoi');ng.draw_graph_on_map(rgb,sparse,str(navdir),'sparse_vor_rgb');ng.draw_graph_on_map(free.astype(np.uint8),sparse,str(navdir),'sparse_vor')
report=dict(source=str(source),destination=str(dest),nodes=sparse.number_of_nodes(),edges=sparse.number_of_edges(),components=sorted(map(len,components),reverse=True),zone_nodes={name:sum(bool(test(pos[0])) for pos in positions.values()) for name,test in [('A',lambda x:x<4.4),('corridor',lambda x:4.4<=x<=9.6),('B',lambda x:x>9.6)]},dense_edges_rejected=removed,unsafe_sparse_chords_replaced=restored,all_edges_validated=True,robot_not_moved=True,navigation_profile=profile)
meta.update(name=meta.get('name',source.name)+' · Go2导航修正',created=time.time(),navigation_profile=profile,source_map=str(source),navigation_revision='go2-nav-v2');(dest/'map-info.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2));(dest/'navigation-repair.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));(ROOT/'state/navigation-repair-result.json').write_text(json.dumps(report,ensure_ascii=False));print(json.dumps(report,ensure_ascii=False),flush=True)
