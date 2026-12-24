"""Offline archive: use separate room and object fields for local CLIP."""
import json

def available():
    return False

def validate_result(text):
 result=json.loads(text)
 if not isinstance(result,dict) or set(result)!={'room','object'}:raise ValueError('查询字段格式无效')
 room=result['room'];obj=result['object']
 if room is not None and (not isinstance(room,str) or len(room)>200):raise ValueError('房间描述无效')
 if not isinstance(obj,str) or not obj.strip() or len(obj)>500:raise ValueError('目标描述无效')
 return (room or '').strip(),obj.strip()

def parse_instruction(instruction):
    raise ValueError('当前版本仅支持本地 CLIP 查询，请分别填写房间和物体。')
