"""Repeatable pose and grasp acceptance tests and a MuJoCo video capture."""
import csv
import json
from collections import Counter
from statistics import mean

import mujoco as mj
import numpy as np

from grasp_node import CAMERA, PickFailure, down_rotation


def run(lab, mode, out):
    out.mkdir(parents=True, exist_ok=True)
    if mode == "demo":
        from PIL import Image, ImageDraw
        frames = out / "frames"
        frames.mkdir(exist_ok=True)
        color = ""
        i = 0
        next_frame = 0.
        with mj.Renderer(lab.m, width=800, height=600) as renderer,                 mj.Renderer(lab.m, width=224, height=168) as sensor:
            def capture(_):
                nonlocal i, next_frame
                if lab.d.time < next_frame:
                    return
                next_frame += 1/24
                renderer.update_scene(lab.d, camera="overview")
                sensor.update_scene(lab.d, camera=CAMERA)
                img = Image.fromarray(renderer.render())
                img.paste(Image.fromarray(sensor.render()), (560, 62))
                draw = ImageDraw.Draw(img)
                draw.rectangle((0,0,800,52),fill="#152330")
                draw.text((17,15),"NERO  /  TABLETOP PICK LAB", fill="#e2efff", font_size=20)
                draw.rectangle((560, 230, 784, 254), fill="#152330")
                draw.text((568, 233), "WRIST CAMERA", fill="#e2efff", font_size=14)
                draw.text((17,571), f"MOCK 3D DETECTION     TARGET: {color.upper():5s}     SIM {lab.d.time:5.1f} s",
                          fill="white", font_size=17, stroke_width=2, stroke_fill="black")
                img.save(frames / f"{i:06d}.jpg", quality=89)
                i += 1
            lab.on_step=capture
            for color in lab.cubes:
                lab.settle(.28)
                lab.pick(color,CAMERA,lab.camera_point(lab.xyz(color)))
            lab.settle(.9)
        return

    tests=[]
    names=list(lab.cubes)
    rng=np.random.default_rng(588)
    for color in names:
        x,y=lab.cfg["targets"][color]["pick_xy"]
        for trial in range(1,11):
            lab.reset()
            try:
                measured=lab.move([x,y,lab.cfg["surface_z"]+lab.cfg["cube_edge_m"]/2+lab.cfg["hover_m"]],
                                  down_rotation(lab.cfg["targets"][color].get("yaw_rad",0.)))
                tests.append(["pose",color,trial,1,"","",round(measured[0]*1000,2),round(measured[1],2)])
            except PickFailure as error:
                tests.append(["pose",color,trial,0,error.reason,str(error),"",""])
    for trial in range(1,11):
        lab.reset()
        for color in names:
            try:
                # Preserve the seeded world offsets from the former overhead camera.
                noise = rng.uniform(-.001, .001, 3) * [1., -1., -1.]
                measured=lab.pick(color,CAMERA,lab.camera_point(lab.xyz(color)+noise))
                tests.append(["grasp",color,trial,1,"","",round(measured*1000,2),""])
            except PickFailure as error:
                tests.append(["grasp",color,trial,0,error.reason,str(error),"",""])
                lab.reset()
    with (out/"trials.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.writer(file)
        writer.writerow(["test","target","attempt","success","reason","detail","error_mm","error_deg"])
        writer.writerows(tests)
    summary=[]
    for kind in ("pose","grasp"):
        for color in names:
            group=[row for row in tests if row[0]==kind and row[1]==color]
            errors=[row[6] for row in group if row[3]]
            summary.append({"test":kind,"target":color,"attempts":len(group),"successes":len(errors),
                            "percentage":100*len(errors)/len(group),"mean_error_mm":round(mean(errors),2) if errors else None,
                            "failures":dict(Counter(row[4] for row in group if not row[3]))})
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
