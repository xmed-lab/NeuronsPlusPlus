from PIL import Image
from torchvision import transforms
from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch
import numpy as np
import h5py
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

root_dir = '/suanfs/usrhome/hnwang/Datasets/NSD'


processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b", revision="51572668da0eb669e01a189dc22abe6088589a24", cache_dir='./pretrained_weights')
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b", revision="51572668da0eb669e01a189dc22abe6088589a24", cache_dir='./pretrained_weights', torch_dtype=torch.float16
)
model.to(device)

f = h5py.File(f'{root_dir}/coco_images_224_float16.hdf5', 'r')
images = f['images']
print(images.shape)
all_predcaptions = []
for i in tqdm(range(images.shape[0])):
    x = images[i].reshape(224, 224, 3)
    x = (x * 255).astype(np.uint8)
    # print(f"\033[92m i {x.shape, x.max(), x.min()} \033[0m")

    x = transforms.ToPILImage()(x)

    # print(f"\033[92m {np.array(x).shape} \033[0m")

    inputs = processor(images=x, return_tensors="pt").to(device, torch.float16)

    generated_ids = model.generate(**inputs)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    all_predcaptions = np.hstack((all_predcaptions, generated_text))
    print(f"\033[92m {generated_text, all_predcaptions.shape} \033[0m")

torch.save(all_predcaptions, f'{root_dir}/coco_image_caption.pt')

