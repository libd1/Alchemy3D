from alchemy3d.pipelines import Pipeline
from alchemy3d.utils.postprocessing_fast.export import mesh2glb_fast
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
mesh2glb_fast(
    output,
    aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target=1000000,
    texture_size=4096,
    output_path='example.glb',
)
print(f'GLB conversion took {time.time() - start}s')