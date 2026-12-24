"""Small explicit Chinese object vocabulary for the English CLIP encoder."""
import re


def normalize_query(text):
    text=text.strip()
    if not text:raise ValueError('请输入目标物体或描述')
    if not re.search('[\u4e00-\u9fff]',text):return text
    if any(x in text for x in ('可以坐','能坐','坐的地方','休息的地方')):return 'a place to sit'
    nouns={'椅子':'chair','座椅':'chair','沙发':'sofa','桌子':'table','餐桌':'dining table','茶几':'coffee table',
        '植物':'plant','盆栽':'potted plant','花瓶':'vase','书架':'shelf','柜子':'cabinet','电视':'television','床':'bed','门':'door'}
    colors={'红色':'red','蓝色':'blue','绿色':'green','白色':'white','黑色':'black','黄色':'yellow'}
    for word,english in nouns.items():
        if word in text:
            color=next((value for key,value in colors.items() if key in text),'')
            return (color+' '+english).strip()
    raise ValueError('暂不识别这个中文物体名，请改用英文描述，如 chair 或 a place to sit')
