import time
import os
from options.test_options import TestOptions
from data.data_loader import CreateDataLoader
from models.models import create_model
from util.visualizer import Visualizer
from util import html
from PIL import Image
import numpy as np

# Parse options
opt = TestOptions().parse()
opt.display_id = 0
opt.display_port = 8097
opt.nThreads = 0          # ✅ run in main thread (no multiprocessing)
opt.batchSize = 1         # test code only supports batchSize = 1
opt.serial_batches = True # no shuffle
opt.no_flip = True        # no flip

# Load data
data_loader = CreateDataLoader(opt)
dataset = data_loader.load_data()
model = create_model(opt)
visualizer = Visualizer(opt)

# Create HTML page for results
web_dir = os.path.join(opt.results_dir, opt.name, f"{opt.phase}_{opt.which_epoch}")
webpage = html.HTML(web_dir, f"Experiment = {opt.name}, Phase = {opt.phase}, Epoch = {opt.which_epoch}")

# Testing loop
for i, data in enumerate(dataset):
    if i >= opt.how_many:
        break

    model.set_input(data)
    model.test()
    visuals = model.get_current_visuals()
    img_path = model.get_image_paths()
    print(f"Processing image... {img_path}")

    # ✅ Handle both 3D and 4D array cases safely
    fake_B = visuals['fake_B']
    if fake_B.ndim == 4:  # [1, C, H, W]
        fake_B = fake_B[0].transpose(1, 2, 0)
    elif fake_B.ndim == 3:  # already [H, W, C]
        pass
    else:
        raise ValueError(f"Unexpected shape for fake_B: {fake_B.shape}")

    # Normalize to 0–255
    fake_B = ((fake_B + 1) / 2 * 255).astype(np.uint8)

    # Save deblurred output
    output_path = os.path.join(web_dir, f"deblurred_{i}.png")
    Image.fromarray(fake_B).save(output_path)

    # Save to HTML visualizer as well
    visualizer.save_images(webpage, visuals, img_path)

# Save HTML results
webpage.save()
print("✅ Testing complete! Check your results folder:")
print(f"    {web_dir}")
