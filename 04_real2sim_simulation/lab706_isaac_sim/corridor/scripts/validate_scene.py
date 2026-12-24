"""Bounded MuJoCo solver tests: contact, friction, hinge response and limits."""
import argparse,json,math,shutil,tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scene_runtime import SceneRuntime

def augmented(root,probes):
    tree=ET.parse(root/'models/lab1112.xml');xml=tree.getroot();xml.find('compiler').set('meshdir','')
    for mesh in xml.find('asset').findall('mesh'):mesh.set('file',str(root/'assets/meshes'/Path(mesh.get('file')).name))
    key=xml.find('keyframe')
    if key is not None:xml.remove(key)
    for p in probes:
        b=ET.SubElement(xml.find('worldbody'),'body',name=p['name'],pos=' '.join(map(str,p['pos'])),gravcomp=str(p.get('gravcomp',0)))
        ET.SubElement(b,'freejoint',name=p['name']+'_joint')
        ET.SubElement(b,'inertial',pos='0 0 0',mass='1',diaginertia='.00666667 .00666667 .00666667')
        ET.SubElement(b,'geom',name=p['name']+'_geom',type=p.get('type','sphere'),size=p.get('size','.1'),friction='.8 .005 .0001',rgba='.8 .2 .2 1')
    model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    return model,data
def oid(model,typ,name):return mujoco.mj_name2id(model,typ,name)
def contact_names(model,data):
    return [(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom[0])),mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom[1]))) for c in data.contact[:data.ncon]]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=ap.parse_args();root=a.root.resolve()
    sim=SceneRuntime(root);m,d=sim.model,sim.data
    report={'engine':'MuJoCo','engine_version':mujoco.__version__,'tests':{},'physical_parameters_are_estimates':True}
    initial_penetration=max([max(0.,-c.dist) for c in d.contact[:d.ncon]] or [0.])
    assert initial_penetration<.002,('initial penetration',initial_penetration)
    assert np.isclose(sim.angles()[next(i for i,v in enumerate(sim.leaves) if v['door_id']=='door_03')],-43.4)
    assert all(np.isclose(sim.angles()[i],0.) for i,v in enumerate(sim.leaves) if v['door_id']=='stair_door_01')
    initial=d.qpos.copy();sim.step(1000)
    drift=float(np.rad2deg(abs(d.qpos-initial)).max());assert drift<.5,drift
    report['tests']['initial_state_and_2s_hold']={'passed':True,'max_initial_penetration_m':initial_penetration,'max_angle_drift_deg':drift,'door03_deg':-43.4,'staircase_deg':[0,0]}
    points=sim.manifest['floor_test_points'];probes=[{'name':'drop_'+str(i),'pos':[v['point_m'][0],v['point_m'][1],1.0]} for i,v in enumerate(points)]
    fm,fd=augmented(root,probes);seen=set()
    for _ in range(1200):
        mujoco.mj_step(fm,fd)
        for pair in contact_names(fm,fd):
            for i in range(len(points)):
                if 'drop_'+str(i)+'_geom' in pair:seen.add(i)
    floors=[]
    for i,point in enumerate(points):
        bid=oid(fm,mujoco.mjtObj.mjOBJ_BODY,'drop_'+str(i));z=float(fd.xpos[bid,2])
        assert i in seen and abs(z-.1)<.008,(point['id'],z)
        floors.append({'floor':point['id'],'rest_center_z_m':z,'contact_observed':True})
    report['tests']['floor_drop_all_regions']={'passed':True,'results':floors,'simulation_seconds':fd.time}
    walls=[v for v in sim.manifest['static'] if v['role']=='wall' and v['normal'] is not None]
    # Select a long wall by its actual OBJ volume/extent, avoiding short piers.
    import trimesh
    wall=max(walls,key=lambda v:trimesh.load(root/v['visual_mesh'],force='mesh').volume)
    normal=np.array(wall['normal'],float);normal/=np.linalg.norm(normal);center=np.array(wall['position_m'])
    wm,wd=augmented(root,[{'name':'wall_probe','pos':(center+normal*.8).tolist(),'gravcomp':1}])
    jid=oid(wm,mujoco.mjtObj.mjOBJ_JOINT,'wall_probe_joint');vadr=wm.jnt_dofadr[jid];bid=oid(wm,mujoco.mjtObj.mjOBJ_BODY,'wall_probe');wd.qvel[vadr:vadr+3]=-normal*1.2;wall_hit=False
    for _ in range(650):
        mujoco.mj_step(wm,wd)
        wall_hit|=any('wall_probe_geom' in pair and any(name.startswith('col_'+wall['id']+'_') for name in pair) for pair in contact_names(wm,wd))
    distance=float(np.dot(wd.xpos[bid]-center,normal));assert wall_hit and distance>.08,(wall_hit,distance)
    report['tests']['wall_impact']={'passed':True,'wall':wall['id'],'contact_observed':wall_hit,'final_signed_center_distance_m':distance,'tunnelled':False}
    p=next(v['point_m'] for v in points if v['id']=='floor_lobby');slide=[]
    for mu in [.8,.02]:
        sm,sd=augmented(root,[{'name':'slider','pos':[p[0],p[1],.4],'type':'box','size':'.1 .1 .1'}])
        for gi in range(sm.ngeom):sm.geom_friction[gi,:]=[mu,0,0]
        for _ in range(400):mujoco.mj_step(sm,sd)
        j=oid(sm,mujoco.mjtObj.mjOBJ_JOINT,'slider_joint');va=sm.jnt_dofadr[j];sd.qvel[va]=1.
        for _ in range(500):mujoco.mj_step(sm,sd)
        speed=float(np.linalg.norm(sd.qvel[va:va+2]));assert np.isfinite(speed) and speed<1.3,speed
        slide.append({'sliding_friction':mu,'final_speed_m_s':speed})
    assert slide[0]['final_speed_m_s']<.1 and .5<slide[1]['final_speed_m_s']<1.3,slide
    report['tests']['friction_changes_sliding']={'passed':True,'results':slide}
    sim.reset();sim.hold=False;i=next(i for i,v in enumerate(sim.leaves) if v['door_id']=='door_03');j=oid(m,mujoco.mjtObj.mjOBJ_JOINT,sim.leaves[i]['joint']);anchor=d.xanchor[j].copy();start=sim.angles()[i]
    sim.push(i,-35,.5);sim.step(450);change=float(sim.angles()[i]-start);anchor_error=float(np.linalg.norm(d.xanchor[j]-anchor))
    assert abs(change)>3 and anchor_error<1e-7,(change,anchor_error)
    report['tests']['hinge_torque_response']={'passed':True,'torque_Nm':-35,'duration_s':.5,'angle_change_deg':change,'anchor_displacement_m':anchor_error}
    lm=mujoco.MjModel.from_xml_path(str(root/'models/lab1112.xml'));lm.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    jid=oid(lm,mujoco.mjtObj.mjOBJ_JOINT,sim.leaves[i]['joint']);qa=lm.jnt_qposadr[jid];da=lm.jnt_dofadr[jid];limit_results=[]
    for sign in [-1,1]:
        ld=mujoco.MjData(lm)
        for _ in range(1600):ld.qfrc_applied[da]=sign*150;mujoco.mj_step(lm,ld)
        angle=float(np.rad2deg(ld.qpos[qa]));lo,hi=sim.leaves[i]['limit_deg'];assert lo-.6<=angle<=hi+.6,(lo,angle,hi)
        assert abs(angle-(lo if sign<0 else hi))<2.
        limit_results.append({'torque_Nm':sign*150,'rest_angle_deg':angle})
    report['tests']['joint_limits_under_torque']={'passed':True,'configured_deg':sim.leaves[i]['limit_deg'],'results':limit_results,'contacts_disabled_to_isolate_joint_limit':True}
    with tempfile.TemporaryDirectory(prefix='lab1112_portability_') as temp:
        dest=Path(temp);shutil.copytree(root/'models',dest/'models');(dest/'assets').mkdir();shutil.copytree(root/'assets/meshes',dest/'assets/meshes')
        relocated=mujoco.MjModel.from_xml_path(str(dest/'models/lab1112.xml'));assert relocated.njnt==m.njnt
    report['tests']['relocated_asset_load']={'passed':True,'absolute_runtime_asset_paths':False}
    report['all_passed']=True;report['counts']=sim.manifest['counts']
    out=root/'reports/physics_validation.json';out.write_text(json.dumps(report,indent=2))
    text='# 物理验证报告\n\n引擎：MuJoCo '+mujoco.__version__+'。以下为实际求解器步进结果，测试探针不包含在正式场景中。\n\n'
    for name,result in report['tests'].items():text+='- '+name+'：通过。\n'
    text+='\n详细数值见physics_validation.json。物理参数是估计值；模型尺度仍沿用暂定尺度。USD有独立格式验证报告，不等同于PhysX运行测试。\n'
    (root/'reports/physics_validation.md').write_text(text);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
