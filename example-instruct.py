from alchemy3d.pipelines import Alchemy3DInstructPipeline
import o_voxel 
import time 
pipe = Alchemy3DInstructPipeline.from_pretrained(model_name_or_path='libadi/Alchemy3D-Instruct')
pipe.cuda()
print(f'pipeline loaded')
with open('./assets/examples/edits/01/instruction.txt', 'r') as f:
    instruction = f.read()
print(f'instruction: {instruction}')
output = pipe.run(
    source='./assets/examples/edits/01/source.glb', 
    instruction=instruction,
    comparison_video='example-instruct.mp4'
)[0]

start = time.time()
glb = o_voxel.postprocess.to_glb(
    vertices            =   output.vertices,
    faces               =   output.faces,
    attr_volume         =   output.attrs,
    coords              =   output.coords,
    attr_layout         =   output.layout,
    voxel_size          =   output.voxel_size,
    aabb                =   [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target   =   1000000,
    texture_size        =   4096,
    remesh              =   True,
    remesh_band         =   1,
    remesh_project      =   0,
    verbose             =   False
)
print(f'GLB convertion took {time.time() - start}s')
glb.export('example-instruct.glb')