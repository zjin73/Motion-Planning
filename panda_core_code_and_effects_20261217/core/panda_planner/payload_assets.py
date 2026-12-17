"""Exact homogeneous box inertia and fixed grasp; original robot URDF untouched."""
from pathlib import Path
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
import numpy as np
import pybullet_data
from .paths import resource_root

DENSITY = .2 / (.06 * .06 * .08)


def payload_specs(cfg):
    n = len(cfg['multi']['base_transforms'])
    specs = cfg['multi'].get('payloads', [dict(size_m=[.06, .06, .08]) for _ in range(n)])
    if len(specs) != n:
        raise ValueError('One payload specification per arm is required')
    result = []
    for item in specs:
        size = np.array(item['size_m'], dtype=float)
        if size.shape != (3,) or np.any(size <= 0) or size[1] > .08:
            raise ValueError('Positive box sizes required; grasp width must fit the 8 cm opening')
        density = float(item.get('density_kg_m3', DENSITY))
        mass = density * float(np.prod(size))
        inertia = mass / 12 * np.array([size[1]**2+size[2]**2, size[0]**2+size[2]**2, size[0]**2+size[1]**2])
        # Preserve the original proximal box face relative to the grasp TCP.
        offset = [0., 0., .025 + .5*(size[2]-.08)]
        if not np.isfinite(density) or density <= 0 or not np.isfinite(size).all():
            raise ValueError('Payload dimensions and density must be finite and positive')
        result.append(dict(enabled=bool(item.get('enabled', True)), size_m=size.tolist(), density_kg_m3=density, mass_kg=mass,
                           principal_inertia_kg_m2=inertia.tolist(), tcp_offset_m=offset))
    return result


def build_assets(root, spec):
    source = resource_root()/'robots/panda'
    if not spec.get('enabled', True):
        return source/'panda.urdf'
    dest = Path(root)/'assets'
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest/'meshes').exists():
        shutil.copytree(source/'meshes', dest/'meshes')
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
    target = dest/f'panda_payload_{signature}.urdf'
    if target.exists():
        return target
    tree = ET.parse(source/'panda.urdf')
    robot = tree.getroot()
    for mesh in robot.iter('mesh'):
        mesh.set('filename', mesh.get('filename').replace('package://', ''))
    link = ET.SubElement(robot, 'link', name='transport_payload')
    inertial = ET.SubElement(link, 'inertial')
    ET.SubElement(inertial, 'origin', xyz='0 0 0', rpy='0 0 0')
    ET.SubElement(inertial, 'mass', value=str(spec['mass_kg']))
    ix, iy, iz = map(str, spec['principal_inertia_kg_m2'])
    ET.SubElement(inertial, 'inertia', ixx=ix, iyy=iy, izz=iz, ixy='0', ixz='0', iyz='0')
    for kind in ('visual', 'collision'):
        node = ET.SubElement(link, kind)
        ET.SubElement(node, 'origin', xyz='0 0 0', rpy='0 0 0')
        ET.SubElement(ET.SubElement(node, 'geometry'), 'box', size=' '.join(map(str, spec['size_m'])))
        if kind == 'visual':
            ET.SubElement(ET.SubElement(node, 'material', name='payload_color'), 'color', rgba='0 .45 .7 1')
    joint = ET.SubElement(robot, 'joint', name='payload_mount', type='fixed')
    ET.SubElement(joint, 'parent', link='panda_grasptarget')
    ET.SubElement(joint, 'child', link='transport_payload')
    ET.SubElement(joint, 'origin', xyz=' '.join(map(str, spec['tcp_offset_m'])), rpy='0 0 0')
    tree.write(target, encoding='utf-8', xml_declaration=True)
    metadata = dict(spec, source_urdf=str(source/'panda.urdf'),
        source_sha256=hashlib.sha256((source/'panda.urdf').read_bytes()).hexdigest(),
        grasp='Ideal fixed grasp; no new pickup, release, slip or force-closure model.',
        density_basis='Modeling assumption preserving the original 0.2 kg / 60x60x80 mm box density.',
        changed='Only fixed payload dimensions, mass, diagonal box inertia and fixed mount offset.')
    target.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return target
