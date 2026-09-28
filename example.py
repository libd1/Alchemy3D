from alchemy3d.pipelines import Pipeline
import o_voxel 
import time 
# Alternatives: libadi/Alchemy3D-Turbo, libadi/Alchemy3D-Flux 
# If any have trouble accessing huggingface, use modelscope model name:
# libd55/Alchemy3D, libd55/Alchemy3D-Turbo, libd55/Alchemy3D-Flux
pipe = Pipeline.from_pretrained(model_name_or_path='libadi/Alchemy3D')
pipe.cuda()
print(f'pipeline loaded')

# In comparison video, the source asset is that after encode-decode
# which would be different from input source.glb due to reconstruction error 
# from both VAEs and O-Voxel representation
output = pipe.run(
    source='./assets/examples/edits/01/source.glb', 
    image='./assets/examples/edits/01/target_image.png',
    comparison_video='example.mp4'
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
glb.export('example.glb')