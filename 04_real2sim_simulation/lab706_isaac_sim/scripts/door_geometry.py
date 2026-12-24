"""Shared standard-library geometry for Blender and OpenUSD door builders."""
import math

BOX_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]

def box(center, dimensions):
    x, y, z = (v / 2 for v in dimensions)
    vertices = [(center[0] + a, center[1] + b, center[2] + c)
                for a, b, c in [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
                                (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]]
    return vertices, BOX_FACES

def cylinder(center, radius, height, segments=12):
    vertices = [(center[0] + radius * math.cos(2 * math.pi * i / segments),
                 center[1] + radius * math.sin(2 * math.pi * i / segments),
                 center[2] + z) for z in (-height/2, height/2) for i in range(segments)]
    faces = [tuple(reversed(range(segments))), tuple(range(segments, 2*segments))]
    faces += [(i, (i+1)%segments, (i+1)%segments+segments, i+segments) for i in range(segments)]
    return vertices, faces

def frame_components(opening):
    x0, x1, h = opening['x_min_m'], opening['x_max_m'], opening['height_m']
    y = opening['wall_inner_y_m'] + opening['wall_thickness_m']/2
    depth = opening['wall_thickness_m'] + .010
    return [dict(name='LeftJamb', center=[x0-.025,y,h/2], dimensions=[.05,depth,h], material='frame'),
            dict(name='RightJamb', center=[x1+.025,y,h/2], dimensions=[.05,depth,h], material='frame'),
            dict(name='Lintel', center=[(x0+x1)/2,y,h+.025], dimensions=[x1-x0+.10,depth,.05], material='frame')]

def leaf_components(leaf):
    side, w, h, t, b = (leaf[k] for k in ('panel_side','width_m','height_m','thickness_m','bottom_gap_m'))
    items = [dict(name='Panel', center=[side*w/2,0,b+h/2], dimensions=[w,t,h], material=leaf['visual_material'], collision=True)]
    handle_x = side*(w-.095)
    for face, sign in [('Inside',-1),('Outside',1)]:
        items.append(dict(name='HandlePlate'+face, center=[handle_x,sign*(t/2+.003),1.02], dimensions=[.032,.006,.14], material='hardware', collision=False))
        items.append(dict(name='HandleLever'+face, center=[handle_x-side*.035,sign*(t/2+.022),1.04], dimensions=[.11,.028,.018], material='hardware', collision=False))
    for i,z in enumerate((b+.25,b+h/2,b+h-.25)):
        items.append(dict(name='Hinge'+str(i+1), center=[0,0,z], radius=.014, height=.075, material='hardware', collision=False))
    return items

def geometry(item):
    return box(item['center'], item['dimensions']) if 'dimensions' in item else cylinder(item['center'], item['radius'], item['height'])

def linear_rgb(hex_value):
    values = [int(hex_value[i:i+2],16)/255 for i in (1,3,5)]
    return [x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in values]

def leaf_center_world(leaf, opening_degrees=0.):
    a = math.radians(opening_degrees * leaf['opening_sign'])
    x = leaf['panel_side'] * leaf['width_m']/2
    hx,hy,hz = leaf['hinge_position_m']
    return (hx+math.cos(a)*x, hy+math.sin(a)*x,
            hz+leaf['bottom_gap_m']+leaf['height_m']/2), a
