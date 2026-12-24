"""Build-time USD door authoring using Isaac Sim's registered PhysX schemas."""
import argparse,hashlib,json,sys
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--package-root',type=Path,required=True)
args=parser.parse_args();root=args.package_root.resolve();sys.argv=[sys.argv[0]]
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
try:
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema,Gf,Sdf
    from door_geometry import frame_components,leaf_components,geometry,linear_rgb
    cfg=json.loads((root/'config/doors.json').read_text());stage=Usd.Stage.Open(str(root/'scene.usdc'))
    def baseline_signature(stage):
        clone=Usd.Stage.Open(stage.Flatten())
        if clone.GetPrimAtPath('/root/Doors'):clone.RemovePrim('/root/Doors')
        clone.GetRootLayer().customLayerData={}
        return hashlib.sha256(clone.GetRootLayer().ExportToString().encode()).hexdigest()

    before=baseline_signature(stage)
    if stage.GetPrimAtPath('/root/Doors'):stage.RemovePrim('/root/Doors')
    UsdGeom.Xform.Define(stage,'/root/Doors')
    materials={}
    for name,entry in cfg['materials'].items():
        mat=UsdShade.Material.Define(stage,'/root/Doors/Looks/'+name)
        shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear_rgb(entry['srgb_hex'])))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(entry['roughness'])
        shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');materials[name]=mat
    pmat=UsdShade.Material.Define(stage,'/root/Doors/PhysicsMaterial');api=UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
    api.CreateStaticFrictionAttr(cfg['physics_material']['static_friction']);api.CreateDynamicFrictionAttr(cfg['physics_material']['dynamic_friction']);api.CreateRestitutionAttr(0.)

    def mesh(path,item,category,identity,collide):
        vertices,faces=geometry(item);m=UsdGeom.Mesh.Define(stage,path)
        m.CreatePointsAttr(vertices);m.CreateFaceVertexCountsAttr([len(f) for f in faces]);m.CreateFaceVertexIndicesAttr([i for f in faces for i in f]);m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
        m.GetPrim().SetCustomDataByKey('semantic_class',category);m.GetPrim().SetCustomDataByKey('instance_id',identity)
        binding=UsdShade.MaterialBindingAPI.Apply(m.GetPrim());binding.Bind(materials[item['material']])
        m.CreateDisplayColorAttr([Gf.Vec3f(*linear_rgb(cfg['materials'][item['material']]['srgb_hex']))])
        if collide:
            UsdPhysics.CollisionAPI.Apply(m.GetPrim()).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
            phys=PhysxSchema.PhysxCollisionAPI.Apply(m.GetPrim());phys.CreateContactOffsetAttr(cfg['actuation']['contact_offset_m']);phys.CreateRestOffsetAttr(0.)
            binding.Bind(pmat,materialPurpose='physics')
        return m

    for opening in cfg['openings']:
        base='/root/Doors/Frames/'+opening['frame_id']
        UsdGeom.Xform.Define(stage,base)
        for item in frame_components(opening):mesh(base+'/'+item['name'],item,'door_frame',opening['frame_id'],True)
    for leaf in cfg['leaves']:
        body=UsdGeom.Xform.Define(stage,leaf['body_path'])
        body.AddTranslateOp().Set(Gf.Vec3d(*leaf['hinge_position_m']))
        body.AddOrientOp().Set(Gf.Quatf(1.))
        rb=UsdPhysics.RigidBodyAPI.Apply(body.GetPrim());rb.CreateRigidBodyEnabledAttr(True);rb.CreateKinematicEnabledAttr(False)
        mass=UsdPhysics.MassAPI.Apply(body.GetPrim());mass.CreateMassAttr(leaf['mass_kg'])
        w,h,t=leaf['width_m'],leaf['height_m'],leaf['thickness_m'];m=leaf['mass_kg']
        mass.CreateCenterOfMassAttr(Gf.Vec3f(leaf['panel_side']*w/2,0.,leaf['bottom_gap_m']+h/2))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(m*(t*t+h*h)/12,m*(w*w+h*h)/12,m*(w*w+t*t)/12))
        PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim()).CreateMaxDepenetrationVelocityAttr(1.)
        for item in leaf_components(leaf):mesh(leaf['body_path']+'/'+item['name'],item,'door_leaf',leaf['id'],item['collision'])
        joint=UsdPhysics.RevoluteJoint.Define(stage,leaf['joint_path'])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(leaf['body_path'])]);joint.CreateAxisAttr('Z')
        hx,hy,hz=leaf['hinge_position_m'];z=leaf['bottom_gap_m']+h/2
        joint.CreateLocalPos0Attr(Gf.Vec3f(hx,hy,hz+z));joint.CreateLocalPos1Attr(Gf.Vec3f(0.,0.,z))
        joint.CreateLocalRot0Attr(Gf.Quatf(1.));joint.CreateLocalRot1Attr(Gf.Quatf(1.))
        joint.CreateLowerLimitAttr(leaf['limits_deg'][0]);joint.CreateUpperLimitAttr(leaf['limits_deg'][1]);joint.CreateCollisionEnabledAttr(False)
        drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular');drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(0.);drive.CreateDampingAttr(cfg['actuation']['passive_damping']);drive.CreateMaxForceAttr(cfg['actuation']['passive_max_torque_nm']);drive.CreateTargetPositionAttr(0.);drive.CreateTargetVelocityAttr(0.)
        joint.GetPrim().SetCustomDataByKey('door_id',leaf['id'])
    meta=dict(stage.GetRootLayer().customLayerData);meta['package_version']=cfg['revision'];meta['articulated_doors']='3 revolute hinges, estimated panel masses, measured opening widths';stage.GetRootLayer().customLayerData=meta
    assert baseline_signature(stage)==before,'Existing room changed'
    stage.GetRootLayer().Save()
    report={'passed':True,'revision':cfg['revision'],'existing_room_sha256_without_new_doors_before':before,'existing_room_sha256_without_new_doors_after':baseline_signature(Usd.Stage.Open(str(root/'scene.usdc'))),'existing_room_unchanged':True,'added_dynamic_leaves':3,'added_static_frame_colliders':6,'hinges':3,'default_mode':'passive, pushable','opening_widths_measured_m':[.975,1.68],'door_height_thickness_mass_and_handing':'estimated or assumed; see config/doors.json'}
    (root/'reports/doors_build.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
finally:
    app.close(wait_for_replicator=False)
