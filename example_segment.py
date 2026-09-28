from alchemy3d.pipelines import Alchemy3DSegmentPipeline
pipe = Alchemy3DSegmentPipeline.from_pretrained(model_name_or_path='libadi/Alchemy3D-Segment')
pipe.cuda()
print(f'pipeline loaded')

# Adjust the number of views 
images = ['./assets/examples/segment/01/instance/002.png', './assets/examples/segment/01/instance/003.png']
meshes, preds = pipe.run(
    source = './assets/examples/segment/01/source.glb',
    image = [images],
    return_label = True, 
    comparison_video='example-segment.mp4'
)
