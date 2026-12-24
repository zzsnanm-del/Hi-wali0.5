"""Render actual DualMap observation masks; IDs follow native object UUIDs."""
import colorsys
import json
from pathlib import Path

import cv2
import numpy as np


class InstanceRegistry:
    def __init__(self,path):
        self.path=Path(path)
        self.ids=json.loads(self.path.read_text()) if self.path.exists() else {}

    def identify(self,uid):
        uid=str(uid)
        if uid not in self.ids:self.ids[uid]=max(self.ids.values(),default=0)+1
        return self.ids[uid]

    def color(self,uid):
        number=self.identify(uid)
        return tuple(int(v*255) for v in colorsys.hsv_to_rgb((number*.61803398875)%1,.7,1.))

    def save(self):
        temporary=self.path.with_suffix('.tmp.json')
        temporary.write_text(json.dumps(self.ids,ensure_ascii=False))
        temporary.replace(self.path)


def render_instances(rgb,entries,registry):
    """Entries contain native masks, class names and associated native UUIDs."""
    output=rgb.copy();records=[]
    for item in entries:
        mask=np.asarray(item['mask'],dtype=bool)
        if mask.shape!=rgb.shape[:2] or not mask.any():continue
        uid=str(item['uid']);number=registry.identify(uid);color=registry.color(uid)
        output[mask]=(.55*output[mask]+.45*np.asarray(color)).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output,contours,-1,color,1)
        x1,y1,x2,y2=np.asarray(item['xyxy'],dtype=int)
        x1=int(np.clip(x1,0,rgb.shape[1]-1));y1=int(np.clip(y1,14,rgb.shape[0]-1))
        label=f"{item['label']} #{number:03d}"
        cv2.rectangle(output,(x1,y1),(int(x2),int(y2)),color,1)
        (width,height),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.36,1)
        cv2.rectangle(output,(x1,y1-height-4),(x1+width+3,y1+2),(8,14,25),-1)
        cv2.putText(output,label,(x1+1,y1-1),cv2.FONT_HERSHEY_SIMPLEX,.36,color,1,cv2.LINE_AA)
        records.append(dict(uid=uid,instance_id=number,label=item['label'],color=list(color),
                            confidence=float(item['confidence']),pixels=int(mask.sum())))
    return output,records
