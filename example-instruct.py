from alchemy3d.pipelines import Alchemy3DInstructPipeline
from alchemy3d.utils.postprocessing_fast.export import mesh2glb_fast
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
mesh2glb_fast(
    output,
    aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target=1000000,
    texture_size=4096,
    output_path='example-instruct.glb',
)
print(f'GLB conversion took {time.time() - start}s')